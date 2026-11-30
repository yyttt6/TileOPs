#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <torch/csrc/utils/pybind.h>

#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

struct Extent {
    c10::Device device{c10::kCPU};
    std::uintptr_t start{};
    std::uintptr_t end{};
};

struct OutputSpec {
    std::vector<int64_t> shape;
    at::ScalarType dtype;
    bool contiguous;
};

bool check_storage(const py::tuple& inputs, const py::tuple& outputs,
                   const py::type& tensor_type,
                   const std::vector<OutputSpec>* specs = nullptr,
                   const std::optional<c10::Device>& expected_device = std::nullopt) {
    const auto output_count = outputs.size();
    if (inputs.size() != 3 || (output_count != 1 && output_count != 3)) {
        return false;
    }
    std::array<Extent, 6> extents;
    for (std::size_t i = 0; i < 3 + output_count; ++i) {
        py::handle item = i < 3 ? inputs[i] : outputs[i - 3];
        if (reinterpret_cast<PyObject*>(Py_TYPE(item.ptr())) != tensor_type.ptr()) {
            return false;
        }
        const auto tensor = item.cast<at::Tensor>();
        if (tensor.layout() != c10::kStrided || tensor.is_meta() ||
            tensor.numel() == 0 || !tensor.has_storage()) {
            return false;
        }
        if (i >= 3 && specs != nullptr) {
            const auto& spec = (*specs)[i - 3];
            if (tensor.unsafeGetTensorImpl()->has_symbolic_sizes_strides() ||
                tensor.sizes() != at::IntArrayRef(spec.shape) || tensor.scalar_type() != spec.dtype ||
                (expected_device && tensor.device() != *expected_device) ||
                (spec.contiguous && !tensor.is_contiguous())) {
                return false;
            }
        }
        const auto storage = tensor.storage();
        const auto start = reinterpret_cast<std::uintptr_t>(storage.data_ptr().get());
        const auto size = storage.nbytes();
        if (start == 0 || size == 0 || size > std::numeric_limits<std::uintptr_t>::max() - start) {
            return false;
        }
        const auto end = start + size;
        const auto device = tensor.device();
        if (i >= 3) {
            for (std::size_t j = 0; j < i; ++j) {
                const auto& other = extents[j];
                if (device == other.device && start < other.end && other.start < end) {
                    return false;
                }
            }
        }
        extents[i] = {device, start, end};
    }
    return true;
}

bool independent_storage(const py::tuple& inputs, const py::tuple& outputs,
                         const py::type& tensor_type) {
    return check_storage(inputs, outputs, tensor_type);
}

py::cpp_function bind_result_checker(const py::tuple& slots, const py::object& device,
                                     const py::type& tensor_type) {
    std::vector<OutputSpec> specs;
    for (const auto item : slots) {
        const auto slot = item.cast<py::tuple>();
        specs.push_back({slot[0].cast<std::vector<int64_t>>(), slot[1].cast<at::ScalarType>(),
                         slot[2].cast<bool>()});
    }
    const auto expected_device =
        device.is_none() ? std::nullopt : std::optional{device.cast<c10::Device>()};
    return py::cpp_function([specs = std::move(specs), expected_device, tensor_type](
                                const py::tuple& inputs, const py::tuple& outputs) {
        return outputs.size() == specs.size() &&
               check_storage(inputs, outputs, tensor_type, &specs, expected_device);
    });
}

py::object input_keys(const py::tuple& inputs, const py::type& tensor_type,
                      bool grad_enabled, std::size_t alignment) {
    if (inputs.size() != 3 || alignment == 0) {
        return py::none();
    }
    py::tuple keys(3);
    for (std::size_t i = 0; i < 3; ++i) {
        py::handle item = inputs[i];
        if (reinterpret_cast<PyObject*>(Py_TYPE(item.ptr())) != tensor_type.ptr()) {
            return py::none();
        }
        const auto tensor = item.cast<at::Tensor>();
        if (tensor.device().type() != c10::DeviceType::PrivateUse1 || tensor.layout() != c10::kStrided ||
            tensor.is_conj() || tensor.is_neg() || (grad_enabled && tensor.requires_grad()) ||
            !tensor.has_storage() || tensor.unsafeGetTensorImpl()->has_symbolic_sizes_strides()) {
            return py::none();
        }
        const auto rank = tensor.dim();
        py::tuple shape(rank), strides(rank);
        for (int64_t dim = 0; dim < rank; ++dim) {
            shape[dim] = py::int_(tensor.size(dim));
            strides[dim] = py::int_(tensor.stride(dim));
        }
        const auto address = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
        keys[i] = py::make_tuple(shape, strides, item.attr("dtype"), item.attr("device"),
                                 address % alignment == 0);
    }
    return keys;
}

auto allocate_pre(const at::TensorOptions& bf16, const at::TensorOptions& fp32,
                  int64_t splits, int64_t batch, int64_t hidden) {
    return std::make_tuple(
        at::empty({splits, 16, 32}, fp32),
        at::empty({splits, 16, 8}, fp32),
        at::empty({batch, 4, hidden}, bf16),
        at::empty({batch, hidden}, bf16),
        at::empty({batch, 4}, fp32));
}

py::cpp_function bind_pre_allocator(const at::Tensor& sample, int64_t splits,
                                    int64_t batch, int64_t hidden) {
    const auto bf16 = sample.options().dtype(at::kBFloat16);
    const auto fp32 = sample.options().dtype(at::kFloat);
    return py::cpp_function([=]() {
        return allocate_pre(bf16, fp32, splits, batch, hidden);
    }, py::call_guard<py::gil_scoped_release>());
}

py::cpp_function bind_pre_runner(py::object launch, int64_t splits, int64_t batch, int64_t hidden) {
    return py::cpp_function([launch = std::move(launch), splits, batch, hidden](
                                const at::Tensor& phi, const at::Tensor& x, const at::Tensor& bias) {
        auto [partial, squares, residual, layer, weights] = [&]() {
            py::gil_scoped_release release;
            return allocate_pre(x.options(), bias.options(), splits, batch, hidden);
        }();
        launch(x, phi, partial, squares, partial, squares, bias, weights, residual, layer);
        return std::make_tuple(residual.view(x.sizes()), layer, weights);
    });
}

py::cpp_function bind_post_runner(py::object launch, int64_t batch, int64_t hidden) {
    const std::array<int64_t, 3> shape{batch, 4, hidden};
    return py::cpp_function([launch = std::move(launch), shape](
                                const at::Tensor& layer, const at::Tensor& weights,
                                const at::Tensor& residual) {
        auto output = residual.new_empty(shape);
        auto residual_view = residual.view(shape);
        launch(layer, weights, residual_view, output);
        return output.view(residual.sizes());
    });
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("independent_storage", &independent_storage);
    module.def("bind_result_checker", &bind_result_checker);
    module.def("input_keys", &input_keys);
    module.def("bind_pre_allocator", &bind_pre_allocator);
    module.def("bind_pre_runner", &bind_pre_runner);
    module.def("bind_post_runner", &bind_post_runner);
}
