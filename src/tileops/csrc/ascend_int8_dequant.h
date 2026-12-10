#pragma once

#include <tl_templates/ascend/common.h>

#include "cce_aicore_intrinsics.h"
namespace tileops {

// Transfer an INT32 accumulator from L0C to GM with per-tensor BF16
// dequantization.
__aicore__ inline void l0c_to_bf16_dequant(__gm__ bfloat16_t* dst,
                                           __cc__ int32_t* src, uint16_t n,
                                           uint16_t m, uint16_t dst_row_gap,
                                           __gm__ float* scale_a,
                                           __gm__ float* scale_b) {
  // Both scales are read from GM here rather than staged through UB: the cube
  // task this runs in may not touch vector-core memory. The MMA writes L0C on
  // PIPE_M and the fixpipe drains it on PIPE_FIX. TileLang sees a call_extern
  // as scalar work and brackets it with PIPE_M -> PIPE_S sync, which does not
  // order the fixpipe against the MMA; without this the drain reads the
  // previous tile's accumulator. Order the two pipes explicitly.
  asc_set_l0c_copy_nz_para(1, 0, 0);
  // The scale goes in as a packed config, not as the (float, offset, is_signed)
  // overload: that overload exists only from CANN 9.2, and on 9.1 the symbol
  // resolves to nothing for dav-3510, so the kernel links and then faults. This
  // is the same bit layout the 9.2 overload assembles internally, so it works
  // on both.
  //   bit 46      is_signed
  //   bits 37..45 offset (9 bits)
  //   bits 13..31 scale's float32 bits, low 13 masked off
  float scale = scale_a[0] * scale_b[0];
  uint32_t scale_bits;
  __builtin_memcpy(&scale_bits, &scale, sizeof(scale_bits));
  uint64_t prequant = (static_cast<uint64_t>(0) << 46) |
                      (static_cast<uint64_t>(0) << 37) |
                      static_cast<uint64_t>(scale_bits & 0xFFFFE000u);
  asc_set_l0c_copy_prequant(prequant);
  // Use the compiler intrinsic enum for per-tensor scaling; the PTO cost-model
  // enum assigns different numbers. The trailing flags select NZ-to-ND and
  // disable ReLU.
  asc_copy_l0c2gm(dst, src, n, m, dst_row_gap, m,
                  static_cast<asc_store_l2_cache_mode>(0),
                  static_cast<asc_unit_flag_mode>(0),
                  static_cast<asc_quant_mode>(QS322BF16_PRE),
                  static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
}

}  // namespace tileops
