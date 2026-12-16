#include "denox/compiler/implement/shaders/conv/ConcatConvCMShader.hpp"
#include "denox/common/ActivationFunction.hpp"
#include "denox/common/FilterMode.hpp"
#include "denox/common/TensorDataType.hpp"
#include "denox/common/TensorFormat.hpp"
#include "denox/compiler/Options.hpp"
#include "denox/diag/invalid_state.hpp"
#include "denox/io/fs/File.hpp"
#include "denox/memory/container/uvec2.hpp"
#include "denox/memory/dtype/dtype.hpp"
#include "denox/memory/tensor/BiasLayout.hpp"
#include "denox/memory/tensor/FilterLayout.hpp"
#include "denox/memory/tensor/FitlerDescriptor.hpp"
#include <algorithm>
#include <fmt/format.h>

namespace denox::compiler::shaders {

ConcatConvCMShader::ConcatConvCMShader(spirv::GlslCompiler *compiler,
                                       const CompileOptions &options)
    : m_compiler(compiler),
      m_subgroupControl(
          options.deviceInfo.subgroup.controlProperties.supported &&
          options.deviceInfo.subgroup.controlProperties.supportedSubgroupSizes
                  .size() > 1),
      m_optimizationLevel(options.optimizationLevel) {

  if (!options.deviceInfo.subgroup.supportsBasicOps) {
    return;
  }
  if (!options.deviceInfo.subgroup.supportsBallotOps) {
    return;
  }

  if (!options.features.enableConcatConvFusion) {
    return;
  }
  if (!options.features.coopmat) {
    return;
  }
  if (options.deviceInfo.coopmat.supported == false) {
    return;
  }

  if (options.optimizationLevel >= 5) {
    { // Generate config space.

      memory::small_vector<uint32_t, 2> subgroupSizes;
      if (m_subgroupControl) {
        const auto &ss = options.deviceInfo.subgroup.controlProperties
                             .supportedSubgroupSizes;
        subgroupSizes.assign(ss.begin(), ss.end());
      } else {
        assert(options.deviceInfo.subgroup.subgroupSize != 0);
        subgroupSizes.push_back(options.deviceInfo.subgroup.subgroupSize);
      }

      for (const uint32_t subgroupSize : subgroupSizes) {

        memory::small_vector<std::pair<uint32_t, denox::CoopmatShape>, 3>
            coopmatShapes;

        size_t coopmat_shape_space;
        if (options.optimizationLevel >= 5) {
          coopmat_shape_space = 3;
        } else {
          coopmat_shape_space = 1;
        }

        for (const denox::CoopmatShape &shape :
             options.deviceInfo.coopmat.shapes) {
          if (!shape.subgroupScope || shape.acctype != memory::Dtype::F16 ||
              shape.atype != memory::Dtype::F16 ||
              shape.btype != memory::Dtype::F16 ||
              shape.ctype != memory::Dtype::F16) {
            continue;
          }
          if ((shape.M % 8 != 0) || (shape.K % 8 != 0) || (shape.N % 8 != 0)) {
            continue;
          }
          if (shape.M == 16 && shape.K == 16 && shape.N == 16) {
            coopmatShapes.emplace_back(10, shape);
          } else if (shape.M == 16 && shape.K == 8 && shape.N == 8) {
            coopmatShapes.emplace_back(5, shape);
          } else if (shape.M == 16 && shape.K == 8 && shape.N == 16) {
            coopmatShapes.emplace_back(8, shape);
          } else {
            coopmatShapes.emplace_back(0, shape);
          }
        }
        std::ranges::stable_sort(coopmatShapes,
                                 [](const auto &lhs, const auto &rhs) {
                                   return lhs.first >= rhs.first;
                                 });
        coopmatShapes.resize(
            std::min<size_t>(coopmatShapes.size(), coopmat_shape_space));
        for (const auto &[_, cm_a] : coopmatShapes) {
          const uint32_t cm_m = cm_a.M;
          const uint32_t a_cm_k = cm_a.K;
          const uint32_t cm_n = cm_a.N;

          for (const auto &[_, cm_b] : coopmatShapes) {
            if (cm_a.M != cm_b.M) {
              continue;
            }
            if (cm_a.N != cm_b.N) {
              continue;
            }
            const uint32_t b_cm_k = cm_b.K;

            const uint32_t acc_register_estimate = (cm_m * cm_n) / subgroupSize;

            const uint32_t A_a_register_estimate =
                (cm_m * a_cm_k) / subgroupSize;
            const uint32_t A_b_register_estimate =
                (a_cm_k * cm_n) / subgroupSize;

            const uint32_t B_a_register_estimate =
                (cm_m * b_cm_k) / subgroupSize;
            const uint32_t B_b_register_estimate =
                (b_cm_k * cm_n) / subgroupSize;

            for (uint32_t wg_m = 1; wg_m < 16; ++wg_m) {
              for (uint32_t wg_n = 1; wg_n < 16; ++wg_n) {
                const uint32_t workgroup_size = wg_m * wg_n * subgroupSize;
                if (workgroup_size < 128 ||
                    workgroup_size > options.deviceInfo.limits
                                         .maxComputeWorkGroupInvocations) {
                  continue; // unreasonable workgroup size
                }
                for (uint32_t sg_m = 1; sg_m < 8; ++sg_m) {
                  for (uint32_t sg_n = 1; sg_n < 8; ++sg_n) {
                    for (uint32_t a_sg_k = 1; a_sg_k < 8; ++a_sg_k) {
                      for (uint32_t b_sg_k = 1; b_sg_k < 8; ++b_sg_k) {
                        const uint32_t coopmats_register_estimate =
                            acc_register_estimate * sg_n * sg_m +
                            std::min(A_a_register_estimate * sg_m +
                                         A_b_register_estimate * sg_n,
                                     B_a_register_estimate * sg_m *
                                         B_b_register_estimate * sg_n);

                        const uint32_t A_prefetch_A_QQ =
                            (cm_m * a_cm_k * a_sg_k * sg_m) / 8;
                        if (A_prefetch_A_QQ % wg_n != 0) {
                          continue;
                        }

                        const uint32_t B_prefetch_A_QQ =
                            (cm_m * b_cm_k * b_sg_k * sg_m) / 8;
                        if (B_prefetch_A_QQ % wg_n != 0) {
                          continue;
                        }

                        const uint32_t A_prefetch_A_SQQ =
                            A_prefetch_A_QQ / wg_n;

                        const uint32_t B_prefetch_A_SQQ =
                            B_prefetch_A_QQ / wg_n;
                        // 16bytes word fetched per invocation!
                        const uint32_t A_prefetch_A_IQQ =
                            (A_prefetch_A_SQQ + subgroupSize - 1) /
                            subgroupSize;
                        const uint32_t B_prefetch_A_IQQ =
                            (B_prefetch_A_SQQ + subgroupSize - 1) /
                            subgroupSize;

                        const uint32_t A_prefetch_B_QQ =
                            (a_cm_k * cm_n * a_sg_k * sg_n) / 8;
                        if (A_prefetch_B_QQ % wg_m != 0) {
                          continue; // uneven load balancing between subgroups.
                        }

                        const uint32_t B_prefetch_B_QQ =
                            (b_cm_k * cm_n * b_sg_k * sg_n) / 8;
                        if (B_prefetch_B_QQ % wg_m != 0) {
                          continue; // uneven load balancing between subgroups.
                        }

                        const uint32_t A_prefetch_B_SQQ =
                            A_prefetch_B_QQ / wg_m;
                        const uint32_t B_prefetch_B_SQQ =
                            B_prefetch_B_QQ / wg_m;

                        const uint32_t A_prefetch_B_IQQ =
                            (A_prefetch_B_SQQ + subgroupSize - 1) /
                            subgroupSize;

                        const uint32_t B_prefetch_B_IQQ =
                            (B_prefetch_B_SQQ + subgroupSize - 1) /
                            subgroupSize;

                        const uint32_t A_prefetch_A_register_estimate =
                            A_prefetch_A_IQQ * 4; // uvec4
                        const uint32_t A_prefetch_B_register_estimate =
                            A_prefetch_B_IQQ * 4; // uvec4

                        const uint32_t B_prefetch_A_register_estimate =
                            B_prefetch_A_IQQ * 4; // uvec4
                        const uint32_t B_prefetch_B_register_estimate =
                            B_prefetch_B_IQQ * 4; // uvec4

                        const uint32_t A_prefetch_register_estimate =
                            A_prefetch_A_register_estimate +
                            A_prefetch_B_register_estimate;

                        const uint32_t B_prefetch_register_estimate =
                            B_prefetch_A_register_estimate +
                            B_prefetch_B_register_estimate;

                        const uint32_t register_estimate =
                            coopmats_register_estimate +
                            std::max(A_prefetch_register_estimate,
                                     B_prefetch_register_estimate);

                        // register estimate is only proportional to the
                        // register counts, so there is a good chance that 160
                        // estimate corresponds to only 50-60 live registers at
                        // a time.
                        if (register_estimate > 200) {
                          continue; // to many registers (conservative limit,
                                    // because optimizers might reduce this
                                    // drastically)
                        }

                        const uint32_t A_sh_a_size =
                            (wg_m * cm_m * a_cm_k * a_sg_k * sg_m) * 2;

                        const uint32_t B_sh_a_size =
                            (wg_m * cm_m * b_cm_k * b_sg_k * sg_m) * 2;

                        const uint32_t A_sh_b_size =
                            (wg_n * a_cm_k * cm_n * a_sg_k * sg_n) * 2;

                        const uint32_t B_sh_b_size =
                            (wg_n * b_cm_k * cm_n * b_sg_k * sg_n) * 2;

                        const uint32_t sh_out_size =
                            wg_m * wg_n * sg_m * sg_n * cm_m * cm_n * 2;

                        const uint32_t A_sh_size =
                            std::max(A_sh_a_size + A_sh_b_size, sh_out_size);

                        const uint32_t B_sh_size =
                            std::max(B_sh_a_size + B_sh_b_size, sh_out_size);

                        const uint32_t sh_size = std::max(A_sh_size, B_sh_size);

                        static constexpr double WG_SH_OCCUPANCY =
                            0.5; // 75% of max shared memory allowed
                        if (static_cast<double>(sh_size) >
                            static_cast<double>(options.deviceInfo.limits
                                                    .maxComputeSharedMemory) *
                                WG_SH_OCCUPANCY) {
                          continue;
                        }

                        if (options.optimizationLevel > 2) {
                          m_configs.push_back(ConcatConvConfig{
                              .cm_m = cm_m,
                              .a_cm_k = a_cm_k,
                              .b_cm_k = b_cm_k,
                              .cm_n = cm_n,
                              .wg_m = wg_m,
                              .wg_n = wg_n,
                              .sg_m = sg_m,
                              .a_sg_k = a_sg_k,
                              .b_sg_k = b_sg_k,
                              .sg_n = sg_n,
                              .a_async = false,
                              .b_async = false,
                              .subgroupSize = subgroupSize,
                          });
                        }

                        if (options.optimizationLevel > 3) {

                          m_configs.push_back(ConcatConvConfig{
                              .cm_m = cm_m,
                              .a_cm_k = a_cm_k,
                              .b_cm_k = b_cm_k,
                              .cm_n = cm_n,
                              .wg_m = wg_m,
                              .wg_n = wg_n,
                              .sg_m = sg_m,
                              .a_sg_k = a_sg_k,
                              .b_sg_k = b_sg_k,
                              .sg_n = sg_n,
                              .a_async = true,
                              .b_async = false,
                              .subgroupSize = subgroupSize,
                          });
                          m_configs.push_back(ConcatConvConfig{
                              .cm_m = cm_m,
                              .a_cm_k = a_cm_k,
                              .b_cm_k = b_cm_k,
                              .cm_n = cm_n,
                              .wg_m = wg_m,
                              .wg_n = wg_n,
                              .sg_m = sg_m,
                              .a_sg_k = a_sg_k,
                              .b_sg_k = b_sg_k,
                              .sg_n = sg_n,
                              .a_async = false,
                              .b_async = true,
                              .subgroupSize = subgroupSize,
                          });
                        }

                        m_configs.push_back(ConcatConvConfig{
                            .cm_m = cm_m,
                            .a_cm_k = a_cm_k,
                            .b_cm_k = b_cm_k,
                            .cm_n = cm_n,
                            .wg_m = wg_m,
                            .wg_n = wg_n,
                            .sg_m = sg_m,
                            .a_sg_k = a_sg_k,
                            .b_sg_k = b_sg_k,
                            .sg_n = sg_n,
                            .a_async = true,
                            .b_async = true,
                            .subgroupSize = subgroupSize,
                        });

                        // fmt::println("{}x{}/{}x{}   {}x{}/{}x{}   {}x{}   ->
                        // {}",
                        //              cm_m, a_cm_k, b_cm_k, cm_n, sg_m,
                        //              a_sg_k, b_sg_k, sg_n, wg_m, wg_n,
                        //              sh_size);
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }

      if (m_configs.empty()) {
        std::cerr << "Warning: ConcatConvCMShader: Failed to find any valid "
                     "configuration."
                  << std::endl;
      }
      // fmt::println("config space: {}", m_configs.size());
    }
  } else {
    // === Read valid configurations from file ====

    auto fd = io::File::open(
        io::Path::assets() / "compiler/src/denox/compiler/implement/shaders/"
                             "conv/concat_conv_cm.configs",
        io::File::OpenMode::Read);
    std::string str;
    str.resize(fd.size());
    fd.read_exact(std::span<std::byte>(
        reinterpret_cast<std::byte *>(str.data()), str.size()));
    std::stringstream ss(str);

    ConcatConvConfig config;
    while (ss >> config.cm_m >> config.a_cm_k >> config.b_cm_k >> config.cm_n >>
           config.sg_m >> config.a_sg_k >> config.b_sg_k >> config.sg_n >>
           config.wg_m >> config.wg_n >> config.a_async >> config.b_async >>
           config.subgroupSize) {

      // trivial workgroup size checks (should basically never fail)
      if (config.subgroupSize >
          options.deviceInfo.limits.maxComputeWorkGroupSize[0]) {
        continue;
      }
      const uint32_t sg_count = config.wg_m * config.wg_n;
      if (sg_count > options.deviceInfo.limits.maxComputeWorkGroupSize[1]) {
        continue;
      }
      if (1 > options.deviceInfo.limits.maxComputeWorkGroupSize[2]) {
        continue;
      }
      const uint32_t wg_size = sg_count * config.subgroupSize;
      if (wg_size > options.deviceInfo.limits.maxComputeWorkGroupInvocations) {
        continue;
      }

      // check if valid on this device!
      if (options.deviceInfo.subgroup.controlProperties.supported) {
        const bool sg_supported =
            std::ranges::count(options.deviceInfo.subgroup.controlProperties
                                   .supportedSubgroupSizes,
                               config.subgroupSize) != 0;
        if (!sg_supported) {
          continue; // subgroup control available, but subgroupSize invalid.
        }
      } else {
        if (config.subgroupSize != options.deviceInfo.subgroup.subgroupSize) {
          continue; // invalid subgroup size.
        }
      }

      if ((config.cm_m % 8 != 0) || (config.a_cm_k % 8 != 0) ||
          (config.b_cm_k % 8 != 0) || (config.cm_n % 8 != 0)) {
        continue;
      }

      bool a_shape_supported = false;
      for (const denox::CoopmatShape &shape :
           options.deviceInfo.coopmat.shapes) {
        if (shape.atype == memory::Dtype::F16 &&
            shape.btype == memory::Dtype::F16 &&
            shape.ctype == memory::Dtype::F16 &&
            shape.acctype == memory::Dtype::F16 && shape.subgroupScope &&
            shape.M == config.cm_m && shape.K == config.a_cm_k &&
            shape.N == config.cm_n) {
          a_shape_supported = true;
          break;
        }
      }
      bool b_shape_supported = false;
      for (const denox::CoopmatShape &shape :
           options.deviceInfo.coopmat.shapes) {
        if (shape.atype == memory::Dtype::F16 &&
            shape.btype == memory::Dtype::F16 &&
            shape.ctype == memory::Dtype::F16 &&
            shape.acctype == memory::Dtype::F16 && shape.subgroupScope &&
            shape.M == config.cm_m && shape.K == config.b_cm_k &&
            shape.N == config.cm_n) {
          b_shape_supported = true;
          break;
        }
      }
      if (!a_shape_supported || !b_shape_supported) {
        continue;
      }

      const uint32_t acc_register_estimate =
          (config.cm_m * config.cm_n) / config.subgroupSize;

      const uint32_t A_a_register_estimate =
          (config.cm_m * config.a_cm_k) / config.subgroupSize;
      const uint32_t A_b_register_estimate =
          (config.a_cm_k * config.cm_n) / config.subgroupSize;

      const uint32_t B_a_register_estimate =
          (config.cm_m * config.b_cm_k) / config.subgroupSize;
      const uint32_t B_b_register_estimate =
          (config.b_cm_k * config.cm_n) / config.subgroupSize;

      const uint32_t coopmats_register_estimate =
          acc_register_estimate * config.sg_n * config.sg_m +
          std::min(A_a_register_estimate * config.sg_m +
                       A_b_register_estimate * config.sg_n,
                   B_a_register_estimate * config.sg_m * B_b_register_estimate *
                       config.sg_n);

      const uint32_t A_prefetch_A_QQ =
          (config.cm_m * config.a_cm_k * config.a_sg_k * config.sg_m) / 8;
      if (A_prefetch_A_QQ % config.wg_n != 0) {
        continue;
      }

      const uint32_t B_prefetch_A_QQ =
          (config.cm_m * config.b_cm_k * config.b_sg_k * config.sg_m) / 8;
      if (B_prefetch_A_QQ % config.wg_n != 0) {
        continue;
      }

      const uint32_t A_prefetch_A_SQQ = A_prefetch_A_QQ / config.wg_n;

      const uint32_t B_prefetch_A_SQQ = B_prefetch_A_QQ / config.wg_n;
      // 16bytes word fetched per invocation!
      const uint32_t A_prefetch_A_IQQ =
          (A_prefetch_A_SQQ + config.subgroupSize - 1) / config.subgroupSize;
      const uint32_t B_prefetch_A_IQQ =
          (B_prefetch_A_SQQ + config.subgroupSize - 1) / config.subgroupSize;

      const uint32_t A_prefetch_B_QQ =
          (config.a_cm_k * config.cm_n * config.a_sg_k * config.sg_n) / 8;
      if (A_prefetch_B_QQ % config.wg_m != 0) {
        continue; // uneven load balancing between subgroups.
      }

      const uint32_t B_prefetch_B_QQ =
          (config.b_cm_k * config.cm_n * config.b_sg_k * config.sg_n) / 8;
      if (B_prefetch_B_QQ % config.wg_m != 0) {
        continue; // uneven load balancing between subgroups.
      }

      const uint32_t A_prefetch_B_SQQ = A_prefetch_B_QQ / config.wg_m;
      const uint32_t B_prefetch_B_SQQ = B_prefetch_B_QQ / config.wg_m;

      const uint32_t A_prefetch_B_IQQ =
          (A_prefetch_B_SQQ + config.subgroupSize - 1) / config.subgroupSize;

      const uint32_t B_prefetch_B_IQQ =
          (B_prefetch_B_SQQ + config.subgroupSize - 1) / config.subgroupSize;

      const uint32_t A_prefetch_A_register_estimate =
          A_prefetch_A_IQQ * 4; // uvec4
      const uint32_t A_prefetch_B_register_estimate =
          A_prefetch_B_IQQ * 4; // uvec4

      const uint32_t B_prefetch_A_register_estimate =
          B_prefetch_A_IQQ * 4; // uvec4
      const uint32_t B_prefetch_B_register_estimate =
          B_prefetch_B_IQQ * 4; // uvec4

      const uint32_t A_prefetch_register_estimate =
          A_prefetch_A_register_estimate + A_prefetch_B_register_estimate;

      const uint32_t B_prefetch_register_estimate =
          B_prefetch_A_register_estimate + B_prefetch_B_register_estimate;

      const uint32_t register_estimate =
          coopmats_register_estimate +
          std::max(A_prefetch_register_estimate, B_prefetch_register_estimate);

      // register estimate is only proportional to the
      // register counts, so there is a good chance that 160
      // estimate corresponds to only 50-60 live registers at
      // a time.
      if (register_estimate > 200) {
        continue; // to many registers (conservative limit,
                  // because optimizers might reduce this
                  // drastically)
      }

      const uint32_t A_sh_a_size = (config.wg_m * config.cm_m * config.a_cm_k *
                                    config.a_sg_k * config.sg_m) *
                                   2;

      const uint32_t B_sh_a_size = (config.wg_m * config.cm_m * config.b_cm_k *
                                    config.b_sg_k * config.sg_m) *
                                   2;

      const uint32_t A_sh_b_size = (config.wg_n * config.a_cm_k * config.cm_n *
                                    config.a_sg_k * config.sg_n) *
                                   2;

      const uint32_t B_sh_b_size = (config.wg_n * config.b_cm_k * config.cm_n *
                                    config.b_sg_k * config.sg_n) *
                                   2;

      const uint32_t sh_out_size = config.wg_m * config.wg_n * config.sg_m *
                                   config.sg_n * config.cm_m * config.cm_n * 2;

      const uint32_t A_sh_size =
          std::max(A_sh_a_size + A_sh_b_size, sh_out_size);

      const uint32_t B_sh_size =
          std::max(B_sh_a_size + B_sh_b_size, sh_out_size);

      const uint32_t sh_size = std::max(A_sh_size, B_sh_size);

      if (sh_size > options.deviceInfo.limits.maxComputeSharedMemory) {
        continue;
      }

      m_configs.push_back(config);
    }
  }
  assert(!m_configs.empty());

  const auto tensorSupported = [](const TensorInstance &tensor) {
    if (tensor.type != TensorDataType::Float16) {
      return false;
    }
    if (tensor.channels.isSymbolic()) {
      return false;
    }
    if (tensor.storage != TensorStorage::StorageBuffer) {
      return false;
    }
    if (tensor.format != TensorFormat::SSBO_HWC &&
        tensor.format != TensorFormat::SSBO_CHWC8) {
      return false;
    }
    return true;
  };
  {
    Pattern concat_conv_pattern;
    auto concat = concat_conv_pattern.matchEdge();
    auto a = concat->matchSrc(0);
    auto b = concat->matchSrc(1);
    auto x = concat->matchDst();
    auto conv = x->matchOutgoing();
    auto out = conv->matchDst();

    concat->matchRank(2);
    concat->matchValue([](const ComputeOp &op) -> bool {
      return op.tag() == ComputeOpKind::Concat;
    });
    conv->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Conv) {
        return false;
      }
      const auto &conv = op.conv();
      return conv->stride.x == 1 && conv->stride.y == 1 &&
             conv->padding.x == 1 && conv->padding.y == 1 &&
             conv->W->shape().r == 3 && conv->W->shape().s == 3;
    });
    a->matchValue(tensorSupported);
    b->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_concat_conv_pattern = static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(a, b, x, memory::nullopt, concat, conv,
                                  memory::nullopt, out);
    m_capabilities.patterns.emplace_back(std::move(concat_conv_pattern),
                                         std::move(a), std::move(b),
                                         std::move(out));
  }
  if (options.features.enableConvReluFusion) {
    Pattern concat_conv_pattern;
    auto concat = concat_conv_pattern.matchEdge();
    auto a = concat->matchSrc(0);
    auto b = concat->matchSrc(1);
    auto x = concat->matchDst();
    auto conv = x->matchOutgoing();
    auto y = conv->matchDst();
    auto relu = y->matchOutgoing();
    auto out = relu->matchDst();

    concat->matchRank(2);
    concat->matchValue([](const ComputeOp &op) -> bool {
      return op.tag() == ComputeOpKind::Concat;
    });
    conv->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Conv) {
        return false;
      }
      const auto &conv = op.conv();
      return conv->stride.x == 1 && conv->stride.y == 1 &&
             conv->padding.x == 1 && conv->padding.y == 1 &&
             conv->W->shape().r == 3 && conv->W->shape().s == 3;
    });
    relu->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Activation) {
        return false;
      }
      const auto &func = op.activation().func;
      return (func.kind() == ActivationFunctionKind::ReLU) ||
             (func.kind() == ActivationFunctionKind::LeakyReLU);
    });
    a->matchValue(tensorSupported);
    b->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_concat_conv_activation_pattern =
        static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(a, b, x, memory::nullopt, std::move(concat),
                                  std::move(conv), std::move(relu), out);
    m_capabilities.patterns.emplace_back(std::move(concat_conv_pattern),
                                         std::move(a), std::move(b),
                                         std::move(out));
  }

  if (options.features.enableUpsampleConvFusion) {
    Pattern upsample_a_concat_conv_pattern;
    auto concat = upsample_a_concat_conv_pattern.matchEdge();
    auto y = concat->matchSrc(0);
    auto upsample = y->matchIncoming();
    auto a = upsample->matchSrc(0);
    auto b = concat->matchSrc(1);
    auto x = concat->matchDst();
    auto conv = x->matchOutgoing();
    auto out = conv->matchDst();

    concat->matchRank(2);
    concat->matchValue([](const ComputeOp &op) -> bool {
      return op.tag() == ComputeOpKind::Concat;
    });

    upsample->matchRank(1);
    upsample->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Upsample) {
        return false;
      }
      const auto &upsample = op.upsample();
      if (upsample.scalingFactor != 2) {
        return false;
      }
      if (upsample.mode != FilterMode::Nearest) {
        return false;
      }
      return true;
    });

    conv->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Conv) {
        return false;
      }
      const auto &conv = op.conv();
      return conv->stride.x == 1 && conv->stride.y == 1 &&
             conv->padding.x == 1 && conv->padding.y == 1 &&
             conv->W->shape().r == 3 && conv->W->shape().s == 3;
    });
    a->matchValue(tensorSupported);
    b->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_A_upsample_concat_conv_pattern =
        static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(a, b, x, upsample, concat, conv,
                                  memory::nullopt, out);
    m_capabilities.patterns.emplace_back(
        std::move(upsample_a_concat_conv_pattern), std::move(a), std::move(b),
        std::move(out));
  }
  if (options.features.enableUpsampleConvFusion) {
    Pattern upsample_b_concat_conv_pattern;
    auto concat = upsample_b_concat_conv_pattern.matchEdge();
    auto a = concat->matchSrc(0);
    auto y = concat->matchSrc(1);
    auto upsample = y->matchIncoming();
    auto b = upsample->matchSrc(0);
    auto x = concat->matchDst();
    auto conv = x->matchOutgoing();
    auto out = conv->matchDst();

    concat->matchRank(2);
    concat->matchValue([](const ComputeOp &op) -> bool {
      return op.tag() == ComputeOpKind::Concat;
    });

    upsample->matchRank(1);
    upsample->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Upsample) {
        return false;
      }
      const auto &upsample = op.upsample();
      if (upsample.scalingFactor != 2) {
        return false;
      }
      if (upsample.mode != FilterMode::Nearest) {
        return false;
      }
      return true;
    });

    conv->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Conv) {
        return false;
      }
      const auto &conv = op.conv();
      return conv->stride.x == 1 && conv->stride.y == 1 &&
             conv->padding.x == 1 && conv->padding.y == 1 &&
             conv->W->shape().r == 3 && conv->W->shape().s == 3;
    });
    a->matchValue(tensorSupported);
    b->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_B_upsample_concat_conv_pattern =
        static_cast<uint32_t>(m_patternHandles.size());

    m_patternHandles.emplace_back(a, b, x, upsample, concat, conv,
                                  memory::nullopt, out);

    m_capabilities.patterns.emplace_back(
        std::move(upsample_b_concat_conv_pattern), std::move(a), std::move(b),
        std::move(out));
  }

  if (options.features.enableUpsampleConvFusion &&
      options.features.enableConvReluFusion) {
    Pattern upsample_a_concat_conv_relu_pattern;
    auto concat = upsample_a_concat_conv_relu_pattern.matchEdge();
    auto y = concat->matchSrc(0);
    auto upsample = y->matchIncoming();
    auto a = upsample->matchSrc(0);
    auto b = concat->matchSrc(1);

    auto x = concat->matchDst();
    auto conv = x->matchOutgoing();
    auto z = conv->matchDst();
    auto acti = z->matchOutgoing();
    auto out = acti->matchDst();

    concat->matchRank(2);
    concat->matchValue([](const ComputeOp &op) -> bool {
      return op.tag() == ComputeOpKind::Concat;
    });

    upsample->matchRank(1);
    upsample->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Upsample) {
        return false;
      }
      const auto &upsample = op.upsample();
      if (upsample.scalingFactor != 2) {
        return false;
      }
      if (upsample.mode != FilterMode::Nearest) {
        return false;
      }
      return true;
    });

    conv->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Conv) {
        return false;
      }
      const auto &conv = op.conv();
      return conv->stride.x == 1 && conv->stride.y == 1 &&
             conv->padding.x == 1 && conv->padding.y == 1 &&
             conv->W->shape().r == 3 && conv->W->shape().s == 3;
    });
    acti->matchRank(1);
    acti->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Activation) {
        return false;
      }
      const auto &func = op.activation().func;
      return (func.kind() == ActivationFunctionKind::ReLU) ||
             (func.kind() == ActivationFunctionKind::LeakyReLU);
    });

    a->matchValue(tensorSupported);
    b->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_A_upsample_concat_conv_activation_pattern =
        static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(a, b, x, upsample, concat, conv, acti, out);

    m_capabilities.patterns.emplace_back(
        std::move(upsample_a_concat_conv_relu_pattern), std::move(a),
        std::move(b), std::move(out));
  }
  if (options.features.enableUpsampleConvFusion &&
      options.features.enableConvReluFusion) {
    Pattern upsample_b_concat_conv_relu_pattern;
    auto concat = upsample_b_concat_conv_relu_pattern.matchEdge();
    auto a = concat->matchSrc(0);
    auto y = concat->matchSrc(1);
    auto upsample = y->matchIncoming();
    auto b = upsample->matchSrc(0);
    auto x = concat->matchDst();
    auto conv = x->matchOutgoing();
    auto z = conv->matchDst();
    auto acti = z->matchOutgoing();
    auto out = acti->matchDst();

    concat->matchRank(2);
    concat->matchValue([](const ComputeOp &op) -> bool {
      return op.tag() == ComputeOpKind::Concat;
    });

    upsample->matchRank(1);
    upsample->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Upsample) {
        return false;
      }
      const auto &upsample = op.upsample();
      if (upsample.scalingFactor != 2) {
        return false;
      }
      if (upsample.mode != FilterMode::Nearest) {
        return false;
      }
      return true;
    });

    conv->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Conv) {
        return false;
      }
      const auto &conv = op.conv();
      return conv->stride.x == 1 && conv->stride.y == 1 &&
             conv->padding.x == 1 && conv->padding.y == 1 &&
             conv->W->shape().r == 3 && conv->W->shape().s == 3;
    });

    acti->matchRank(1);
    acti->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Activation) {
        return false;
      }
      const auto &func = op.activation().func;
      return (func.kind() == ActivationFunctionKind::ReLU) ||
             (func.kind() == ActivationFunctionKind::LeakyReLU);
    });
    a->matchValue(tensorSupported);
    b->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_B_upsample_concat_conv_activation_pattern =
        static_cast<uint32_t>(m_patternHandles.size());

    m_patternHandles.emplace_back(a, b, x, upsample, concat, conv, acti, out);

    m_capabilities.patterns.emplace_back(
        std::move(upsample_b_concat_conv_relu_pattern), std::move(a),
        std::move(b), std::move(out));
  }
}
// sub-pixel decomposition: [begin, end) of the 3x3 taps summed into each 2x2
// tap, per output phase
static constexpr uint32_t SUBPIXEL_TAPS[2][2][2] = {{{0, 1}, {1, 3}},
                                                    {{0, 2}, {2, 3}}};

bool ConcatConvCMShader::upsamplesA(unsigned int pattern) const {
  return pattern == m_A_upsample_concat_conv_pattern ||
         pattern == m_A_upsample_concat_conv_activation_pattern;
}

std::size_t ConcatConvCMShader::parameterMemorySize(
    const memory::ConstGraph<TensorInstance, ComputeOp> &graph,
    unsigned int pattern,
    const algorithm::ConstGraphMatch<TensorInstance, ComputeOp> &match) const {
  const auto &convPattern = m_patternHandles[pattern].conv;
  memory::EdgeId convId = match[convPattern];
  const ComputeOp &op = graph.get(convId);
  assert(op.tag() == ComputeOpKind::Conv);
  const auto &conv = op.conv();
  std::size_t elemCount = conv->W->shape().elemCount();
  if (upsamplesA(pattern)) {
    const auto &a = graph.get(match[m_patternHandles[pattern].a]);
    const std::size_t A_C = a.channels.constant();
    const std::size_t K = conv->W->shape().k;
    elemCount += (4 * 2 * 2 - 3 * 3) * A_C * K;
  }
  if (conv->B != nullptr) {
    elemCount += conv->B->shape();
  }
  return elemCount * memory::Dtype::F16.size();
}

memory::vector<unsigned int> ConcatConvCMShader::acceptMatch(
    [[maybe_unused]] const memory::ConstGraph<TensorInstance, ComputeOp>
        &opGraph,
    [[maybe_unused]] unsigned int pattern,
    [[maybe_unused]] const algorithm::ConstGraphMatch<TensorInstance, ComputeOp>
        &match) const {
  const auto &patternHandles = m_patternHandles[pattern];
  [[maybe_unused]] const auto &a = opGraph.get(match[patternHandles.a]);
  [[maybe_unused]] const auto &b = opGraph.get(match[patternHandles.b]);
  [[maybe_unused]] const auto &conv =
      opGraph.get(match[patternHandles.conv]).conv();
  [[maybe_unused]] const auto &out = opGraph.get(match[patternHandles.out]);

  const uint32_t A_C = static_cast<uint32_t>(a.channels.constant());
  const uint32_t B_C = static_cast<uint32_t>(b.channels.constant());
  const uint32_t K = static_cast<uint32_t>(out.channels.constant());
  const uint32_t R = conv->W->shape().r;
  const uint32_t S = conv->W->shape().s;

  memory::vector<unsigned int> promissing;
  for (uint32_t c = 0; c < m_configs.size(); ++c) {

    // static constexpr size_t KK_ASYNC_LIMIT = 3;
    static constexpr size_t MAX_CHANNEL_TILE_OVERALLOCATION = 2;
    static constexpr size_t MAX_KTILE_OVERALLOCATION = 2;
    const auto &config = m_configs[c];

    const uint32_t A_RSC = upsamplesA(pattern) ? 2 * 2 * A_C : R * S * A_C;
    const uint32_t B_RSC = R * S * B_C;

    const uint32_t A_ktile = config.a_cm_k * config.a_sg_k;
    const uint32_t B_ktile = config.b_cm_k * config.b_sg_k;

    const uint32_t A_KK = (A_RSC + A_ktile - 1) / A_ktile;
    const uint32_t B_KK = (B_RSC + B_ktile - 1) / B_ktile;

    if (A_KK <= 2 && !config.a_async) {
      continue;
    }
    if (B_KK <= 2 && !config.b_async) {
      continue;
    }
    if (A_KK >= 9 && !config.a_async) {
      continue;
    }
    if (B_KK >= 9 && !config.b_async) {
      continue;
    }

    // output channel tile!
    const uint32_t ctile = config.cm_n * config.sg_n * config.wg_n;
    uint32_t channelDispatchSize = (K + ctile - 1) / ctile;
    if (channelDispatchSize > 1 && K <= 256) {
      continue;
    }

    uint32_t K_eff = std::max(K, config.cm_n);
    if (K_eff * MAX_CHANNEL_TILE_OVERALLOCATION < ctile) {
      continue;
    }

    // POLICY: K % ctile == 0
    if (K % config.cm_n == 0) {
      if (K % ctile != 0) {
        continue;
      }
    } else {
      uint32_t wasted = ctile - (K % ctile);
      if (wasted > config.cm_n) {
        // NOTE: kind of assumptious
        // might run into cases where we generate no configs,
        // or only really shity sg_n = 1 configs
        continue;
      }
    }

    if (A_RSC * MAX_KTILE_OVERALLOCATION < A_ktile) {
      continue;
    }
    if (B_RSC * MAX_KTILE_OVERALLOCATION < B_ktile) {
      continue;
    }

    if (A_RSC % config.a_cm_k == 0) {
      if (A_RSC % A_ktile != 0) {
        continue;
      }
    } else {
      const uint32_t wasted = A_ktile - (A_RSC % A_ktile);
      if (wasted > config.a_cm_k) {
        continue;
      }
    }
    if (B_RSC % config.b_cm_k == 0) {
      if (B_RSC % B_ktile != 0) {
        continue;
      }
    } else {
      const uint32_t wasted = B_ktile - (B_RSC % B_ktile);
      if (wasted > config.b_cm_k) {
        continue;
      }
    }

    // POLICY: wgSize \in [128, 256]
    const uint32_t wgSize = config.wg_m * config.wg_n * config.subgroupSize;
    if (wgSize < 128 || wgSize > 512) {
      continue;
    }

    if (m_optimizationLevel <= 2) {
      if (config.a_async != config.b_async) {
        continue;
      }
      if (config.a_cm_k != config.b_cm_k) {
        continue;
      }
      if (config.a_sg_k != config.b_sg_k) {
        continue;
      }
    }
    promissing.push_back(c);
  }
  // fmt::println("concat-conv-promissing: {}", promissing.size());
  return promissing;
}

static spirv::GlslCompilerInstance direct_conv_cm_compile(
    spirv::GlslCompiler *compiler, const io::Path &srcPath,
    unsigned int subgroupSize, unsigned int A_C, unsigned int B_C,
    unsigned int K, TensorFormat A_inputFormat, TensorFormat B_inputFormat,
    TensorFormat outputFormat,
    memory::optional<ActivationFunction> activationFunction,
    memory::uvec2 kernelSize, memory::uvec2 padding, memory::uvec2 stride,
    bool bias, const ConcatConvConfig &config, bool A_subpixel,
    uint32_t B_scalingFactor, bool subgroupControl,
    //
    memory::FilterLayout *out_A_filterLayout,
    memory::FilterLayout *out_B_filterLayout,
    memory::BiasLayout *out_biasLayout) {
  auto shader = compiler->read(srcPath);
  if (A_C % 8 == 0) {
    shader.define("a_istype", "uvec4");
    shader.define("A_ISTYPE_SIZE", 16);
  } else {
    shader.define("a_istype", "uint16_t");
    shader.define("a_ISTYPE_SIZE", 2);
  }

  if (B_C % 8 == 0) {
    shader.define("b_istype", "uvec4");
    shader.define("B_ISTYPE_SIZE", 16);
  } else {
    shader.define("b_istype", "uint16_t");
    shader.define("B_ISTYPE_SIZE", 2);
  }

  if (K % 8 == 0) {
    shader.define("ostype", "uvec4");
    shader.define("OSTYPE_SIZE", 16);
  } else {
    shader.define("ostype", "uint16_t");
    shader.define("OSTYPE_SIZE", 2);
  }

  if (A_inputFormat == TensorFormat::SSBO_HWC && A_C % 8 == 0) {
    shader.define("A_IN_LAYOUT_HWC8");
  } else if (A_inputFormat == TensorFormat::SSBO_HWC && A_C % 8 != 0) {
    shader.define("A_IN_LAYOUT_HWC");
  } else if (A_inputFormat == TensorFormat::SSBO_CHWC8) {
    shader.define("A_IN_LAYOUT_CHWC8");
  } else {
    diag::invalid_state("ConcatConvCMShader: Invalid A_inputFormat, during "
                        "GLSL macro selection.");
  }

  if (B_inputFormat == TensorFormat::SSBO_HWC && B_C % 8 == 0) {
    shader.define("B_IN_LAYOUT_HWC8");
  } else if (B_inputFormat == TensorFormat::SSBO_HWC && B_C % 8 != 0) {
    shader.define("B_IN_LAYOUT_HWC");
  } else if (B_inputFormat == TensorFormat::SSBO_CHWC8) {
    shader.define("B_IN_LAYOUT_CHWC8");
  } else {
    diag::invalid_state("ConcatConvCMShader: Invalid B_inputFormat, during "
                        "GLSL macro selection.");
  }

  if (outputFormat == TensorFormat::SSBO_HWC && K % 8 == 0) {
    shader.define("OUT_LAYOUT_HWC8");
  } else if (outputFormat == TensorFormat::SSBO_HWC && K % 8 != 0) {
    shader.define("OUT_LAYOUT_HWC");
  } else if (outputFormat == TensorFormat::SSBO_CHWC8) {
    shader.define("OUT_LAYOUT_CHWC8");
  } else {
    diag::invalid_state("ConcatConvCMShader: Invalid outputFormat, during GLSL "
                        "macro selection.");
  }

  if (activationFunction) {
    switch (activationFunction->kind()) {
    case ActivationFunctionKind::ReLU:
      shader.define("ACTIVATION_ReLU");
      break;
    case ActivationFunctionKind::LeakyReLU:
      shader.define("ACTIVATION_LeakyReLU");
      shader.define(
          "ACTIVATION_LeakyReLU_alpha",
          fmt::format("({}f)", activationFunction->leaky_relu().alpha));
      break;
    case ActivationFunctionKind::SiLU:
    case denox::ActivationFunctionKind::Swish:
      diag::invalid_state("ConcatConvCMShader: Invalid activationFunction, "
                          "during GLSL mascro selection.");
      break;
    }
  } else {
    shader.define("ACTIVATION_NONE");
  }

  shader.define("B_SCALING_FACTOR", B_scalingFactor);

  memory::FilterLayout A_filterLayout = memory::FilterLayout::RSCK;
  if ((A_C % config.a_cm_k == 0) &&
      ((config.a_cm_k == 8) || (config.a_cm_k == 16))) {
    if (config.a_cm_k == 8) {
      A_filterLayout = memory::FilterLayout::RSCKC8;
      shader.define("A_FILTER_LAYOUT_RSCKC8");
      shader.define("a_fstype", "uvec4");
      shader.define("A_FSTYPE_SIZE", 16);
    } else if (config.a_cm_k == 16) {
      A_filterLayout = memory::FilterLayout::RSCKC16;
      shader.define("A_FILTER_LAYOUT_RSCKC16");
      shader.define("a_fstype", "uvec4");
      shader.define("A_FSTYPE_SIZE", 16);
    } else {
      diag::invalid_state(
          "ConcatConvCMShader: Invalid cooperative matrix shape, during "
          "GLSL macro selection, of A_filterLayout.");
    }
  } else if (K % config.cm_n == 0 && (config.cm_n == 8 || config.cm_n == 16)) {
    if (config.cm_n == 8) {
      A_filterLayout = memory::FilterLayout::KRSCK8;
      shader.define("A_FILTER_LAYOUT_KRSCK8");
      shader.define("a_fstype", "uvec4");
      shader.define("A_FSTYPE_SIZE", 16);
    } else if (config.cm_n == 16) {
      A_filterLayout = memory::FilterLayout::KRSCK16;
      shader.define("A_FILTER_LAYOUT_KRSCK16");
      shader.define("a_fstype", "uvec4");
      shader.define("A_FSTYPE_SIZE", 16);
    } else {
      diag::invalid_state(
          "ConcatConvCMShader: Invalid cooperative matrix shape, during "
          "GLSL macro selection, of A_filterLayout.");
    }
  } else {
    A_filterLayout = memory::FilterLayout::RSCK;
    shader.define("A_FILTER_LAYOUT_RSCK");
    shader.define("a_fstype", "uint16_t");
    shader.define("A_FSTYPE_SIZE", 2);
  }
  memory::FilterLayout B_filterLayout = memory::FilterLayout::RSCK;
  if ((B_C % config.b_cm_k == 0) &&
      ((config.b_cm_k == 8) || (config.b_cm_k == 16))) {
    if (config.b_cm_k == 8) {
      B_filterLayout = memory::FilterLayout::RSCKC8;
      shader.define("B_FILTER_LAYOUT_RSCKC8");
      shader.define("b_fstype", "uvec4");
      shader.define("B_FSTYPE_SIZE", 16);
    } else if (config.b_cm_k == 16) {
      B_filterLayout = memory::FilterLayout::RSCKC16;
      shader.define("B_FILTER_LAYOUT_RSCKC16");
      shader.define("b_fstype", "uvec4");
      shader.define("B_FSTYPE_SIZE", 16);
    } else {
      diag::invalid_state(
          "ConcatConvCMShader: Invalid cooperative matrix shape, during "
          "GLSL macro selection, of B_filterLayout.");
    }
  } else if (K % config.cm_n == 0 && (config.cm_n == 8 || config.cm_n == 16)) {
    if (config.cm_n == 8) {
      B_filterLayout = memory::FilterLayout::KRSCK8;
      shader.define("B_FILTER_LAYOUT_KRSCK8");
      shader.define("b_fstype", "uvec4");
      shader.define("B_FSTYPE_SIZE", 16);
    } else if (config.cm_n == 16) {
      B_filterLayout = memory::FilterLayout::KRSCK16;
      shader.define("B_FILTER_LAYOUT_KRSCK16");
      shader.define("b_fstype", "uvec4");
      shader.define("B_FSTYPE_SIZE", 16);
    } else {
      diag::invalid_state(
          "ConcatConvCMShader: Invalid cooperative matrix shape, during "
          "GLSL macro selection, of B_filterLayout.");
    }
  } else {
    B_filterLayout = memory::FilterLayout::RSCK;
    shader.define("B_FILTER_LAYOUT_RSCK");
    shader.define("b_fstype", "uint16_t");
    shader.define("B_FSTYPE_SIZE", 2);
  }

  if (A_subpixel) {
    shader.define("A_SUBPIXEL");
    const memory::FilterDescriptor phaseDesc{
        {2, 2, A_C, K}, A_filterLayout, memory::Dtype::F16};
    const std::size_t fstypeSize = A_filterLayout.isVectorized() ? 16 : 2;
    shader.define("A_FILTER_PHASE_SIZE", phaseDesc.byteSize() / fstypeSize);
  }

  if (config.a_async) {
    shader.define("A_ASYNC_READ");
  } else {
    shader.define("A_NASYNC_READ");
  }

  if (config.b_async) {
    shader.define("B_ASYNC_READ");
  } else {
    shader.define("B_NASYNC_READ");
  }

  assert(out_A_filterLayout);
  assert(out_B_filterLayout);
  *out_A_filterLayout = A_filterLayout;
  *out_B_filterLayout = B_filterLayout;

  shader.define("atype", "float16_t");
  shader.define("ATYPE_SIZE", 2);
  shader.define("A_IN_CH", A_C);
  shader.define("B_IN_CH", B_C);
  shader.define("OUT_CH", K);

  shader.define("SG_SIZE", subgroupSize);
  unsigned int subgroupCount = config.wg_n * config.wg_m;
  shader.define("SG_COUNT", subgroupCount);

  shader.define("KERNEL_X", kernelSize.x);
  shader.define("KERNEL_Y", kernelSize.y);
  shader.define("STRIDE_X", stride.x);
  shader.define("STRIDE_Y", stride.y);
  shader.define("PADDING_X", padding.x);
  shader.define("PADDING_Y", padding.y);

  shader.define("SG_M", config.sg_m);
  shader.define("A_SG_K", config.a_sg_k);
  shader.define("B_SG_K", config.b_sg_k);
  shader.define("SG_N", config.sg_n);

  shader.define("WG_M", config.wg_m);
  shader.define("WG_N", config.wg_n);

  shader.define("CM_M", config.cm_m);
  shader.define("A_CM_K", config.a_cm_k);
  shader.define("B_CM_K", config.b_cm_k);
  shader.define("CM_N", config.cm_n);

  if (bias) {
    shader.define("USE_BIAS");
    if (config.cm_n == 8) {
      *out_biasLayout = memory::BiasLayout::C8;
    } else if (config.cm_n == 16) {
      *out_biasLayout = memory::BiasLayout::C16;
    } else {
      *out_biasLayout = memory::BiasLayout::C;
    }
  } else {
    shader.define("NUSE_BIAS");
  }

  if (subgroupControl) {
    shader.define("SG_CONTROL");
  } else {
    shader.define("NSG_CONTROL");
  }

  return shader;
}

void ConcatConvCMShader::implement(
    OpImpl &impl, const memory::ConstGraph<TensorInstance, ComputeOp> &opGraph,
    [[maybe_unused]] unsigned int pattern, unsigned int configKey,
    [[maybe_unused]] const algorithm::ConstGraphMatch<TensorInstance, ComputeOp>
        &match,
    SymGraph &symGraph) const {

  const ConcatConvConfig &config = m_configs[configKey];

  const auto &patternHandles = m_patternHandles[pattern];
  memory::EdgeId convId = match[patternHandles.conv];
  memory::NodeId aId = match[patternHandles.a];
  memory::NodeId bId = match[patternHandles.b];
  // memory::NodeId inId = match[patternHandles.in];
  memory::NodeId outId = match[patternHandles.out];

  const ComputeOp &op = opGraph.get(convId);
  const auto &a = opGraph.get(aId);
  const auto &b = opGraph.get(bId);
  const auto &out = opGraph.get(outId);
  assert(op.tag() == ComputeOpKind::Conv);
  assert(a.channels.isConstant());
  assert(b.channels.isConstant());
  assert(out.channels.isConstant());
  assert(a.type == b.type);

  const ComputeOpConv &conv = op.conv();

  const bool A_subpixel = upsamplesA(pattern);
  uint32_t A_scalingFactor = 1;
  if (A_subpixel) {
    assert(patternHandles.upsample.has_value());
    A_scalingFactor =
        opGraph.get(match[*patternHandles.upsample]).upsample().scalingFactor;
    assert(A_scalingFactor == 2);
  }

  uint32_t B_scalingFactor = 1;
  if (pattern == m_B_upsample_concat_conv_activation_pattern ||
      pattern == m_B_upsample_concat_conv_pattern) {
    assert(patternHandles.upsample.has_value());
    B_scalingFactor =
        opGraph.get(match[*patternHandles.upsample]).upsample().scalingFactor;
  }
  assert(B_scalingFactor == 1);

  memory::optional<ActivationFunction> activationFunction;
  if (patternHandles.relu.has_value()) {
    activationFunction =
        opGraph.get(match[*patternHandles.relu]).activation().func;
  }

  const uint32_t A_C = static_cast<uint32_t>(a.channels.constant());
  const uint32_t B_C = static_cast<uint32_t>(b.channels.constant());
  const uint32_t K = static_cast<uint32_t>(out.channels.constant());
  // const Sym H = in.height;
  // const Sym W = in.width;
  const uint32_t R = conv->W->shape().r;
  const uint32_t S = conv->W->shape().s;

  // dummy values; overwritten in direct_conv_cm_compile
  memory::FilterLayout A_filterLayout = memory::FilterLayout::RSCK;
  memory::FilterLayout B_filterLayout = memory::FilterLayout::RSCK;
  memory::BiasLayout biasLayout = memory::BiasLayout::C;

  auto shader = direct_conv_cm_compile(
      m_compiler, m_srcPath, config.subgroupSize, A_C, B_C, K, //
      a.format, b.format, out.format,                          //
      activationFunction,                                      //
      memory::uvec2(conv->W->shape().r, conv->W->shape().s),   //
      conv->padding, conv->stride, conv->B != nullptr, config, //
      A_subpixel, B_scalingFactor, m_subgroupControl,          //
      &A_filterLayout, &B_filterLayout, &biasLayout);

  std::uint32_t tileX = config.cm_n * config.sg_n * config.wg_n;
  std::uint32_t tileY = config.cm_m;
  std::uint32_t tileZ = config.sg_m * config.wg_m;

  Sym workgroupCountX = symGraph.cdiv(out.channels, tileX, false, false);
  Sym workgroupCountY = symGraph.cdiv(out.width, tileY, false, false);
  Sym workgroupCountZ = symGraph.cdiv(out.height, tileZ, false, false);
  if (A_subpixel) {
    // one workgroup per output phase and low-res tile
    workgroupCountY =
        symGraph.mul(symGraph.cdiv(a.width, tileY, false, false), 2);
    workgroupCountZ =
        symGraph.mul(symGraph.cdiv(a.height, tileZ, false, false), 2);
  }

  auto dispatch = impl.registerDispatch(std::move(shader), workgroupCountX,
                                        workgroupCountY, workgroupCountZ);
  dispatch.setFixedSubgroupSize(config.subgroupSize);

  assert(A_C + B_C == conv->W->shape().c);

  memory::FilterDescriptor A_filterDesc{
      {S, R, A_C, K},
      A_filterLayout,
      memory::Dtype::F16,
  };
  std::size_t A_filterSize = A_filterDesc.byteSize();
  if (A_subpixel) {
    A_filterDesc.shape = {2, 2, A_C, K};
    A_filterSize = 4 * A_filterDesc.byteSize();
  }
  TensorId A_filterTensor = impl.createParameter(
      A_filterSize, TensorDataType::Float16, TensorStorage::StorageBuffer,
      TensorFormat::Optimal,
      [W = conv->W, desc = A_filterDesc,
       A_subpixel]() -> std::vector<std::byte> {
        if (!A_subpixel) {
          memory::FilterTensor filter{desc};
          for (uint32_t r = 0; r < desc.shape.r; ++r) {
            for (uint32_t s = 0; s < desc.shape.s; ++s) {
              for (uint32_t c = 0; c < desc.shape.c; ++c) {
                for (uint32_t k = 0; k < desc.shape.k; ++k) {
                  filter.at(s, r, c, k) = W->at(s, r, c, k);
                }
              }
            }
          }
          return std::vector<std::byte>(filter.span().begin(),
                                        filter.span().end());
        }
        std::vector<std::byte> raw;
        raw.reserve(4 * desc.byteSize());
        for (uint32_t py = 0; py < 2; ++py) {
          for (uint32_t px = 0; px < 2; ++px) {
            memory::FilterTensor filter{desc};
            for (uint32_t r = 0; r < 2; ++r) {
              for (uint32_t s = 0; s < 2; ++s) {
                const auto [r0, r1] = SUBPIXEL_TAPS[py][r];
                const auto [s0, s1] = SUBPIXEL_TAPS[px][s];
                for (uint32_t c = 0; c < desc.shape.c; ++c) {
                  for (uint32_t k = 0; k < desc.shape.k; ++k) {
                    float w = 0;
                    for (uint32_t wr = r0; wr < r1; ++wr) {
                      for (uint32_t ws = s0; ws < s1; ++ws) {
                        w += static_cast<float>(W->at(ws, wr, c, k));
                      }
                    }
                    filter.at(s, r, c, k) = w;
                  }
                }
              }
            }
            raw.insert(raw.end(), filter.span().begin(), filter.span().end());
          }
        }
        return raw;
      });

  memory::FilterDescriptor B_filterDesc{
      {S, R, B_C, K}, B_filterLayout, memory::Dtype::F16};
  TensorId B_filterTensor = impl.createParameter(
      B_filterDesc.byteSize(), TensorDataType::Float16,
      TensorStorage::StorageBuffer, TensorFormat::Optimal,
      [W = conv->W, desc = B_filterDesc, A_C]() -> std::vector<std::byte> {
        memory::FilterTensor filter{desc};
        for (uint32_t r = 0; r < desc.shape.r; ++r) {
          for (uint32_t s = 0; s < desc.shape.s; ++s) {
            for (uint32_t c = 0; c < desc.shape.c; ++c) {
              for (uint32_t k = 0; k < desc.shape.k; ++k) {
                filter.at(s, r, c, k) = W->at(s, r, c + A_C, k);
              }
            }
          }
        }
        std::vector<std::byte> raw(filter.span().begin(), filter.span().end());
        return raw;
      });

  memory::optional<TensorId> biasTensorId = memory::nullopt;
  if (conv->B != nullptr) {
    biasTensorId = impl.createParameter(
        biasLayout.size(conv->B->shape()) * memory::Dtype::F16.size(),
        TensorDataType::Float16, TensorStorage::StorageBuffer,
        TensorFormat::Optimal,
        [B = conv->B, biasLayout]() -> std::vector<std::byte> {
          memory::BiasTensor bias{{B->shape(), biasLayout, memory::Dtype::F16},
                                  B->const_view()};
          std::vector<std::byte> raw(bias.span().begin(), bias.span().end());
          return raw;
        });
  }

  dispatch.addBinding("A_SET", "A_BINDING", Access::ReadOnly, aId);
  dispatch.addBinding("B_SET", "B_BINDING", Access::ReadOnly, bId);
  dispatch.addBinding("OUTPUT_SET", "OUTPUT_BINDING", Access::WriteOnly, outId);
  dispatch.addParamBinding("A_FILTER_SET", "A_FILTER_BINDING", A_filterTensor);
  dispatch.addParamBinding("B_FILTER_SET", "B_FILTER_BINDING", B_filterTensor);
  if (biasTensorId) {
    dispatch.addParamBinding("BIAS_SET", "BIAS_BINDING", *biasTensorId);
  }
  dispatch.addPushConstant(
      PushConstant::Dynamic(out.width, memory::Dtype::U32));
  dispatch.addPushConstant(
      PushConstant::Dynamic(out.height, memory::Dtype::U32));
  dispatch.setSourcePath(m_srcPath);

  Sym areads = symGraph.mul(symGraph.mul(a.width, a.height),
                            A_C * size_of(TensorDataType::Float16));
  Sym breads = symGraph.mul(symGraph.mul(b.width, b.height),
                            B_C * size_of(TensorDataType::Float16));

  Sym inreads = symGraph.add(areads, breads);
  size_t wreads = A_filterSize + conv->W->byteSize() / (A_C + B_C) * B_C +
                  (conv->B ? conv->B->byteSize() : 0ull);

  Sym reads = symGraph.add(wreads, inreads);

  Sym writes = symGraph.mul(symGraph.mul(out.width, out.height),
                            K * size_of(TensorDataType::Float16));
  dispatch.setMemoryReads(reads);
  dispatch.setMemoryWrites(writes);

  dispatch.useCoopmatShape(CoopmatShape{
      .M = config.cm_m,
      .N = config.cm_n,
      .K = config.a_cm_k,
      .atype = memory::Dtype::F16,
      .btype = memory::Dtype::F16,
      .ctype = memory::Dtype::F16,
      .acctype = memory::Dtype::F16,
      .saturatingAccumulation = true,
      .subgroupScope = true,
  });
  if (config.a_cm_k != config.b_cm_k) {
    dispatch.useCoopmatShape(CoopmatShape{
        .M = config.cm_m,
        .N = config.cm_n,
        .K = config.b_cm_k,
        .atype = memory::Dtype::F16,
        .btype = memory::Dtype::F16,
        .ctype = memory::Dtype::F16,
        .acctype = memory::Dtype::F16,
        .saturatingAccumulation = true,
        .subgroupScope = true,
    });
  }
  {

    const uint32_t A_sh_a_size = (config.wg_m * config.cm_m * config.a_cm_k *
                                  config.a_sg_k * config.sg_m) *
                                 2;
    const uint32_t B_sh_a_size = (config.wg_m * config.cm_m * config.b_cm_k *
                                  config.b_sg_k * config.sg_m) *
                                 2;
    const uint32_t A_sh_b_size = (config.wg_n * config.a_cm_k * config.cm_n *
                                  config.a_sg_k * config.sg_n) *
                                 2;
    const uint32_t B_sh_b_size = (config.wg_n * config.b_cm_k * config.cm_n *
                                  config.b_sg_k * config.sg_n) *
                                 2;
    const uint32_t sh_out_size = config.wg_m * config.wg_n * config.sg_m *
                                 config.sg_n * config.cm_m * config.cm_n * 2;
    const uint32_t A_sh_size = std::max(A_sh_a_size + A_sh_b_size, sh_out_size);

    const uint32_t B_sh_size = std::max(B_sh_a_size + B_sh_b_size, sh_out_size);

    const uint32_t sh_size = std::max(A_sh_size, B_sh_size);
    dispatch.setSharedMemory(sh_size);
  }

  const uint32_t A_RSC = A_subpixel ? 2 * 2 * A_C : R * S * A_C;
  dispatch.setFlops(symGraph.mul(symGraph.mul(out.width, out.height),
                                 2 * (A_RSC + R * S * B_C) * K));

  if (A_scalingFactor != 1) {
    if (activationFunction) {
      switch (activationFunction->kind()) {
      case ActivationFunctionKind::ReLU:
        dispatch.setOperation(fmt::format(
            "relu(conv2d(concat([upsample(x,mode=nearest,scaling_factor={}),y],"
            "0),kernel_size=({},{}),bias={},stride=({}"
            ","
            "{}),padding=({},{}),dialation=(1,1)))",
            A_scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y,

            conv->W->shape().s, conv->W->shape().r));
        break;
      case ActivationFunctionKind::LeakyReLU:
        dispatch.setOperation(fmt::format(
            "leaky_relu(conv2d(concat([upsample(x,mode=nearest,scaling_factor={"
            "}),y],0),kernel_size=({},{}),bias={},"
            "stride=({},"
            "{}),padding=({},{}),dialation=(1,1)),alpha={})",
            A_scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y, activationFunction->leaky_relu().alpha));
        break;
      case ActivationFunctionKind::SiLU:
        dispatch.setOperation(fmt::format(
            "silu(conv2d(concat([upsample(x,mode=nearest,scaling_factor={}),y],"
            "0),kernel_size=({},{}),bias={},stride=({}"
            ","
            "{}),padding=({},{}),dialation=(1,1)))",
            A_scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y));
        break;
      case ActivationFunctionKind::Swish:
        dispatch.setOperation(fmt::format(
            "swish(conv2d(concat([upsample(x,mode=nearest,scaling_factor={}),y]"
            ",0),kernel_size=({},{}),bias={},stride=({"
            "},"
            "{}),padding=({},{}),dialation=(1,1)),beta={})",
            A_scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y, activationFunction->swish().beta));
        break;
      }
    } else {
      dispatch.setOperation(
          fmt::format("conv2d(concat([upsample(x,mode=nearest,scaling_factor={}"
                      "),y],0),kernel_size=({},{}),bias={},stride=({},"
                      "{}),padding=({},{}),dialation=(1,1))",
                      A_scalingFactor, conv->W->shape().s, conv->W->shape().r,
                      conv->B != nullptr, conv->stride.x, conv->stride.y,
                      conv->padding.x, conv->padding.y));
    }

  } else if (B_scalingFactor != 1) {
    if (activationFunction) {
      switch (activationFunction->kind()) {
      case ActivationFunctionKind::ReLU:
        dispatch.setOperation(
            fmt::format("relu(conv2d(concat([x,upsample(y,mode=nearest,scaling_"
                        "factor={})],0),kernel_size=({},{}),bias={},stride=({}"
                        ","
                        "{}),padding=({},{}),dialation=(1,1)))",
                        B_scalingFactor, conv->W->shape().s, conv->W->shape().r,
                        conv->B != nullptr, conv->stride.x, conv->stride.y,
                        conv->padding.x, conv->padding.y,

                        conv->W->shape().s, conv->W->shape().r));
        break;
      case ActivationFunctionKind::LeakyReLU:
        dispatch.setOperation(fmt::format(
            "leaky_relu(conv2d(concat([x,upsample(y,mode=nearest,scaling_"
            "factor={})],0),kernel_size=({},{}),bias={},"
            "stride=({},"
            "{}),padding=({},{}),dialation=(1,1)),alpha={})",
            B_scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y, activationFunction->leaky_relu().alpha));
        break;
      case ActivationFunctionKind::SiLU:
        dispatch.setOperation(
            fmt::format("silu(conv2d(concat([x,upsample(y,mode=nearest,scaling_"
                        "factor{}],0),kernel_size=({},{}),bias={},stride=({}"
                        ","
                        "{}),padding=({},{}),dialation=(1,1)))",
                        B_scalingFactor, conv->W->shape().s, conv->W->shape().r,
                        conv->B != nullptr, conv->stride.x, conv->stride.y,
                        conv->padding.x, conv->padding.y));
        break;
      case ActivationFunctionKind::Swish:
        dispatch.setOperation(fmt::format(
            "swish(conv2d(concat([x,upsample(y,mode=nearest,scaling_factor={})]"
            ",0),kernel_size=({},{}),bias={},stride=({"
            "},"
            "{}),padding=({},{}),dialation=(1,1)),beta={})",
            B_scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y, activationFunction->swish().beta));
        break;
      }
    } else {
      dispatch.setOperation(
          fmt::format("conv2d(concat([x,upsample(y,mode=nearest,scaling_factor="
                      "{})],0),kernel_size=({},{}),bias={},stride=({},"
                      "{}),padding=({},{}),dialation=(1,1))",
                      B_scalingFactor, conv->W->shape().s, conv->W->shape().r,
                      conv->B != nullptr, conv->stride.x, conv->stride.y,
                      conv->padding.x, conv->padding.y));
    }
  } else {
    if (activationFunction) {
      switch (activationFunction->kind()) {
      case ActivationFunctionKind::ReLU:
        dispatch.setOperation(fmt::format(
            "relu(conv2d(concat([x,y],0),kernel_size=({},{}),bias={},stride=({}"
            ","
            "{}),padding=({},{}),dialation=(1,1)))",
            conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
            conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y,

            conv->W->shape().s, conv->W->shape().r));
        break;
      case ActivationFunctionKind::LeakyReLU:
        dispatch.setOperation(fmt::format(
            "leaky_relu(conv2d(concat([x,y],0),kernel_size=({},{}),bias={},"
            "stride=({},"
            "{}),padding=({},{}),dialation=(1,1)),alpha={})",
            conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
            conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y,
            activationFunction->leaky_relu().alpha));
        break;
      case ActivationFunctionKind::SiLU:
        dispatch.setOperation(fmt::format(
            "silu(conv2d(concat([x,y],0),kernel_size=({},{}),bias={},stride=({}"
            ","
            "{}),padding=({},{}),dialation=(1,1)))",
            conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
            conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y));
        break;
      case ActivationFunctionKind::Swish:
        dispatch.setOperation(fmt::format(
            "swish(conv2d(concat([x,y],0),kernel_size=({},{}),bias={},stride=({"
            "},"
            "{}),padding=({},{}),dialation=(1,1)),beta={})",
            conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
            conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y,
            activationFunction->swish().beta));
        break;
      }
    } else {
      dispatch.setOperation(fmt::format(
          "conv2d(concat([x,y],0),kernel_size=({},{}),bias={},stride=({},"
          "{}),padding=({},{}),dialation=(1,1))",
          conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
          conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y));
    }
  }
  dispatch.setConfig(
      fmt::format("CM_M={}#A_CM_K={}#B_CM_K={}#CM_N={}#SG_M={}#A_SG_K={}#B_SG_"
                  "K={}#SG_N={}#WG_M={}#WG_N={}#A_ASYNC={}#B_ASYNC={}",
                  config.cm_m, config.a_cm_k, config.b_cm_k, config.cm_n,
                  config.sg_m, config.a_sg_k, config.b_sg_k, config.sg_n,
                  config.wg_m, config.wg_n, config.a_async, config.b_async));

  dispatch.setName(name());
}
memory::string ConcatConvCMShader::name() const { return "concat-conv-cm"; }
} // namespace denox::compiler::shaders
