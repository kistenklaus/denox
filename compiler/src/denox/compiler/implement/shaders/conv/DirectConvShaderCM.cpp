#include "denox/compiler/implement/shaders/conv/DirectConvShaderCM.hpp"
#include "denox/common/ActivationFunction.hpp"
#include "denox/common/FilterMode.hpp"
#include "denox/common/PoolFunction.hpp"
#include "denox/common/TensorFormat.hpp"
#include "denox/compiler/Options.hpp"
#include "denox/compiler/implement/shaders/conv/SubpixelConv.hpp"
#include "denox/diag/invalid_state.hpp"
#include "denox/io/fs/File.hpp"
#include "denox/memory/container/optional.hpp"
#include "denox/memory/container/uvec2.hpp"
#include "denox/memory/dtype/dtype.hpp"
#include "denox/memory/tensor/BiasLayout.hpp"
#include "denox/memory/tensor/BiasTensor.hpp"
#include "denox/memory/tensor/FilterLayout.hpp"
#include "denox/memory/tensor/FilterTensor.hpp"
#include <algorithm>
#include <fmt/format.h>
#include <iostream>

namespace denox::compiler::shaders {

DirectConvShaderCM::DirectConvShaderCM(spirv::GlslCompiler *compiler,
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
  if (!options.features.coopmat) {
    return;
  }
  if (options.deviceInfo.coopmat.supported == false) {
    return;
  }

  if (options.optimizationLevel >= 5) {
    // ==== Generate all valid configurations ====
    {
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

        // special config:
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
            coopmatShapes.emplace_back(0, shape);
          } else if (shape.M == 16 && shape.K == 8 && shape.N == 8) {
            coopmatShapes.emplace_back(8, shape);
          } else if (shape.M == 16 && shape.K == 8 && shape.N == 16) {
            coopmatShapes.emplace_back(5, shape);
          } else {
            coopmatShapes.emplace_back(100, shape);
          }
        }
        std::ranges::stable_sort(coopmatShapes,
                                 [](const auto &lhs, const auto &rhs) {
                                   return lhs.first < rhs.first;
                                 });

        coopmatShapes.resize(
            std::min<size_t>(coopmatShapes.size(), coopmat_shape_space));

        for (const auto &[_, coopmat_shape] : coopmatShapes) {
          const uint32_t cm_m = coopmat_shape.M;
          const uint32_t cm_k = coopmat_shape.K;
          const uint32_t cm_n = coopmat_shape.N;
          if ((cm_m % 8 != 0) || (cm_k % 8 != 0) || (cm_n % 8 != 0)) {
            continue;
          }

          const uint32_t acc_register_estimate = (cm_m * cm_n) / subgroupSize;
          const uint32_t a_register_estimate = (cm_m * cm_k) / subgroupSize;
          const uint32_t b_register_estimate = (cm_k * cm_n) / subgroupSize;

          // very exhaustive search range!!!
          for (uint32_t wg_m = 1; wg_m < 16; ++wg_m) {
            for (uint32_t wg_n = 1; wg_n < 16; ++wg_n) {
              const uint32_t workgroup_size = wg_m * wg_n * subgroupSize;
              if (workgroup_size < 128 ||
                  workgroup_size > options.deviceInfo.limits
                                       .maxComputeWorkGroupInvocations) {
                continue; // unreasonable workgroup size
              }
              for (uint32_t sg_m = 1; sg_m <= 8; ++sg_m) {
                for (uint32_t sg_k = 1; sg_k <= 8; ++sg_k) {
                  for (uint32_t sg_n = 1; sg_n <= 8; ++sg_n) {
                    const uint32_t coopmats_register_estimate =
                        acc_register_estimate * sg_n * sg_m +
                        a_register_estimate * sg_m + b_register_estimate * sg_n;
                    const uint32_t prefetch_A_QQ =
                        (cm_m * cm_k * sg_k * sg_m) / 8;
                    if (prefetch_A_QQ % wg_n != 0) {
                      continue; // invalid configuration (uneven balance)!
                    }
                    const uint32_t prefetch_A_SQQ = prefetch_A_QQ / wg_n;
                    // 16bytes word fetched per invocation!
                    const uint32_t prefetch_A_IQQ =
                        (prefetch_A_SQQ + subgroupSize - 1) / subgroupSize;

                    const uint32_t prefetch_B_QQ =
                        (cm_k * cm_n * sg_k * sg_n) / 8;
                    if (prefetch_B_QQ % wg_m != 0) {
                      continue; // invalid configuration (uneven balance)
                    }
                    const uint32_t prefetch_B_SQQ = prefetch_B_QQ / wg_m;
                    // 16 bytes word fetched per invocation!
                    const uint32_t prefetch_B_IQQ =
                        (prefetch_B_SQQ + subgroupSize - 1) / subgroupSize;

                    const uint32_t prefetch_A_register_estimate =
                        prefetch_A_IQQ * 4; // uvec4
                    const uint32_t prefetch_B_register_estimate =
                        prefetch_B_IQQ * 4; // uvec4

                    const uint32_t register_estimate =
                        coopmats_register_estimate +
                        prefetch_A_register_estimate +
                        prefetch_B_register_estimate;
                    if (register_estimate > 200) {
                      continue; // to many registers (conservative limit,
                                // because optimizers might reduce this
                                // drastically)
                    }
                    const uint32_t sh_a_size =
                        (wg_m * cm_m * cm_k * sg_k * sg_m) * 2;
                    const uint32_t sh_b_size =
                        (wg_n * cm_k * cm_n * sg_k * sg_n) * 2;
                    const uint32_t sh_out_size =
                        wg_m * wg_n * sg_m * sg_n * cm_m * cm_n * 2;
                    const uint32_t sh_size =
                        std::max(sh_a_size + sh_b_size, sh_out_size);

                    // again very conservative limit especially for this
                    // implementation, because it almost doesn't require any
                    // shared memory
                    static constexpr double WG_SH_OCCUPANCY =
                        0.75; // 75% of max shared memory allowed
                    if (static_cast<double>(sh_size) >
                        static_cast<double>(
                            options.deviceInfo.limits.maxComputeSharedMemory) *
                            WG_SH_OCCUPANCY) {
                      continue;
                    }
                    // fmt::println("{}x{}x{}   {}x{}x{}   {}x{}   ->  {}",
                    // cm_m, cm_k,
                    //              cm_n, sg_m, sg_k, sg_n, wg_m, wg_n,
                    //              sh_size);

                    m_configs.push_back(DirectConvConfigCM{
                        .cm_m = cm_m,
                        .cm_k = cm_k,
                        .cm_n = cm_n,
                        .wg_m = wg_m,
                        .wg_n = wg_n,
                        .sg_m = sg_m,
                        .sg_k = sg_k,
                        .sg_n = sg_n,
                        .async = true,
                        .subgroupSize = subgroupSize,
                    });

                    if (options.optimizationLevel > 2) {
                      m_configs.push_back(DirectConvConfigCM{
                          .cm_m = cm_m,
                          .cm_k = cm_k,
                          .cm_n = cm_n,
                          .wg_m = wg_m,
                          .wg_n = wg_n,
                          .sg_m = sg_m,
                          .sg_k = sg_k,
                          .sg_n = sg_n,
                          .async = false,
                          .subgroupSize = subgroupSize,
                      });
                    }
                  }
                }
              }
            }
          }
        }
      }
      if (m_configs.empty()) {
        std::cerr << "Warning: DirectConvShaderCM: Failed to find any valid "
                     "configurations."
                  << std::endl;
      }
    }
  } else {
    // === Read valid configurations from file.
    auto fd = io::File::open(
        io::Path::assets() / "compiler/src/denox/compiler/implement/shaders/"
                             "conv/direct_conv_cm.configs",
        io::File::OpenMode::Read);
    std::string str;
    str.resize(fd.size());
    fd.read_exact(std::span<std::byte>(
        reinterpret_cast<std::byte *>(str.data()), str.size()));
    std::stringstream ss(str);

    DirectConvConfigCM config;
    while (ss >> config.cm_m >> config.cm_k >> config.cm_n >> config.sg_m >>
           config.sg_k >> config.sg_n >> config.wg_m >> config.wg_n >>
           config.async >> config.subgroupSize) {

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

      bool shape_supported = false;
      for (const denox::CoopmatShape &shape :
           options.deviceInfo.coopmat.shapes) {
        if (shape.atype == memory::Dtype::F16 &&
            shape.btype == memory::Dtype::F16 &&
            shape.ctype == memory::Dtype::F16 &&
            shape.acctype == memory::Dtype::F16 && shape.subgroupScope &&
            shape.M == config.cm_m && shape.K == config.cm_k &&
            shape.N == config.cm_n) {
          shape_supported = true;
          break;
        }
      }
      if (!shape_supported) {
        continue;
      }
      if ((config.cm_m % 8 != 0) || (config.cm_k % 8 != 0) ||
          (config.cm_n % 8 != 0)) {
        continue;
      }

      const uint32_t acc_register_estimate =
          (config.cm_m * config.cm_n) / config.subgroupSize;
      const uint32_t a_register_estimate =
          (config.cm_m * config.cm_k) / config.subgroupSize;
      const uint32_t b_register_estimate =
          (config.cm_k * config.cm_n) / config.subgroupSize;

      const uint32_t coopmats_register_estimate =
          acc_register_estimate * config.sg_n * config.sg_m +
          a_register_estimate * config.sg_m + b_register_estimate * config.sg_n;
      const uint32_t prefetch_A_QQ =
          (config.cm_m * config.cm_k * config.sg_k * config.sg_m) / 8;
      if (prefetch_A_QQ % config.wg_n != 0) {
        continue; // invalid configuration (uneven balance)!
      }
      const uint32_t prefetch_A_SQQ = prefetch_A_QQ / config.wg_n;
      // 16bytes word fetched per invocation!
      const uint32_t prefetch_A_IQQ =
          (prefetch_A_SQQ + config.subgroupSize - 1) / config.subgroupSize;

      const uint32_t prefetch_B_QQ =
          (config.cm_k * config.cm_n * config.sg_k * config.sg_n) / 8;
      if (prefetch_B_QQ % config.wg_m != 0) {
        continue; // invalid configuration (uneven balance)
      }
      const uint32_t prefetch_B_SQQ = prefetch_B_QQ / config.wg_m;
      // 16 bytes word fetched per invocation!
      const uint32_t prefetch_B_IQQ =
          (prefetch_B_SQQ + config.subgroupSize - 1) / config.subgroupSize;

      const uint32_t prefetch_A_register_estimate = prefetch_A_IQQ * 4; // uvec4
      const uint32_t prefetch_B_register_estimate = prefetch_B_IQQ * 4; // uvec4

      const uint32_t register_estimate = coopmats_register_estimate +
                                         prefetch_A_register_estimate +
                                         prefetch_B_register_estimate;
      if (register_estimate > 200) {
        continue; // to many registers (conservative limit,
                  // because optimizers might reduce this
                  // drastically)
      }
      const uint32_t sh_a_size = (config.wg_m * config.cm_m * config.cm_k *
                                  config.sg_k * config.sg_m) *
                                 2;
      const uint32_t sh_b_size = (config.wg_n * config.cm_k * config.cm_n *
                                  config.sg_k * config.sg_n) *
                                 2;
      const uint32_t sh_out_size = config.wg_m * config.wg_n * config.sg_m *
                                   config.sg_n * config.cm_m * config.cm_n * 2;
      const uint32_t sh_size = std::max(sh_a_size + sh_b_size, sh_out_size);

      if (sh_size > options.deviceInfo.limits.maxComputeSharedMemory) {
        continue; // invalid amount of shared memory.
      }
      m_configs.push_back(config);
    }
  }

  // ==== Define implementable patterns ========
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
  const auto convSupported = [](const ComputeOp &op) -> bool {
    return op.tag() == ComputeOpKind::Conv;
  };

  {
    Pattern conv_pattern;
    auto in = conv_pattern.matchNode();
    auto conv = in->matchOutgoing();
    conv->matchRank(1);
    conv->matchValue(convSupported);
    auto out = conv->matchDst();

    in->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_conv_pattern = static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(in, memory::nullopt, std::move(conv),
                                  memory::nullopt, memory::nullopt, out, out);
    m_capabilities.patterns.emplace_back(std::move(conv_pattern), std::move(in),
                                         std::move(out));
  }
  if (options.features.enableConvReluFusion) { // possibly more patterns.
    Pattern conv_relu_pattern;
    auto in = conv_relu_pattern.matchNode();
    auto conv = in->matchOutgoing();
    auto inter = conv->matchDst();
    auto relu = inter->matchOutgoing();
    auto out = relu->matchDst();

    conv->matchRank(1);
    conv->matchValue(convSupported);
    relu->matchRank(1);
    relu->matchValue([](const ComputeOp &op) {
      if (op.tag() != ComputeOpKind::Activation) {
        return false;
      }
      const auto &func = op.activation().func;
      return func.kind() == ActivationFunctionKind::ReLU ||
             func.kind() == ActivationFunctionKind::LeakyReLU;
    });

    in->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_conv_activation_pattern = static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(in, memory::nullopt, conv, relu,
                                  memory::nullopt, out, out);
    m_capabilities.patterns.emplace_back(std::move(conv_relu_pattern),
                                         std::move(in), std::move(out));
  }
  if (options.features.enableUpsampleConvFusion) {
    Pattern upsample_conv_pattern;
    auto in = upsample_conv_pattern.matchNode();
    auto upsample = in->matchOutgoing();
    auto x = upsample->matchDst();
    auto conv = x->matchOutgoing();
    auto out = conv->matchDst();

    upsample->matchRank(1);
    upsample->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Upsample) {
        return false;
      }
      return op.upsample().scalingFactor == 2 &&
             op.upsample().mode == FilterMode::Nearest;
    });

    conv->matchRank(1);
    conv->matchValue(convSupported);

    in->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_upsample_conv_pattern = static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(in, upsample, conv, memory::nullopt,
                                  memory::nullopt, out, out);
    m_capabilities.patterns.emplace_back(std::move(upsample_conv_pattern),
                                         std::move(in), std::move(out));
  }
  if (options.features.enableUpsampleConvFusion &&
      options.features.enableConvReluFusion) {
    Pattern upsample_conv_relu_pattern;
    auto in = upsample_conv_relu_pattern.matchNode();
    auto upsample = in->matchOutgoing();
    auto x = upsample->matchDst();
    auto conv = x->matchOutgoing();
    auto y = conv->matchDst();
    auto acti = y->matchOutgoing();
    auto out = acti->matchDst();

    upsample->matchRank(1);
    upsample->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Upsample) {
        return false;
      }
      return op.upsample().scalingFactor == 2 &&
             op.upsample().mode == FilterMode::Nearest;
    });

    conv->matchRank(1);
    conv->matchValue(convSupported);

    acti->matchRank(1);
    acti->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Activation) {
        return false;
      }
      const auto &func = op.activation().func;
      return func.kind() == ActivationFunctionKind::ReLU ||
             func.kind() == ActivationFunctionKind::LeakyReLU;
    });

    in->matchValue(tensorSupported);
    out->matchValue(tensorSupported);

    m_upsample_conv_activation_pattern =
        static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(in, upsample, conv, acti, memory::nullopt,
                                  out, out);
    m_capabilities.patterns.emplace_back(std::move(upsample_conv_relu_pattern),
                                         std::move(in), std::move(out));
  }

  if (options.features.enableConvMaxPoolFusion) {
    Pattern conv_maxpool_pattern;
    auto in = conv_maxpool_pattern.matchNode();
    auto conv = in->matchOutgoing();
    auto x = conv->matchDst();
    auto pool = x->matchOutgoing();
    auto out = pool->matchDst();

    pool->matchRank(1);
    pool->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Pool) {
        return false;
      }
      const auto &pool = op.pool();
      if (pool->func != PoolFunction::Max) {
        return false;
      }
      return pool->kernelSize.x == 2 && pool->kernelSize.y == 2 &&
             pool->padding.x == 0 && pool->padding.y == 0 &&
             pool->stride.x == 2 && pool->stride.y == 2;
    });

    conv->matchRank(1);
    conv->matchValue(convSupported);

    in->matchValue(tensorSupported);
    out->matchValue([](const TensorInstance &tensor) -> bool {
      if (tensor.type != TensorDataType::Float16) {
        return false;
      }
      if (tensor.channels.isSymbolic()) {
        return false;
      }
      if (tensor.channels.constant() % 8 != 0) {
        return false;
      }
      if (tensor.storage != TensorStorage::StorageBuffer) {
        return false;
      }
      if (tensor.format != TensorFormat::SSBO_CHWC8 &&
          tensor.format != TensorFormat::SSBO_HWC) {
        return false;
      }
      return true;
    });

    m_conv_maxpool_pattern = static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(in, memory::nullopt, std::move(conv),
                                  memory::nullopt, pool, x, out);
    m_capabilities.patterns.emplace_back(std::move(conv_maxpool_pattern),
                                         std::move(in), std::move(out));
  }
  if (options.features.enableConvMaxPoolFusion &&
      options.features.enableConvReluFusion) { // possibly more patterns.
    Pattern conv_relu_maxpool_pattern;
    auto in = conv_relu_maxpool_pattern.matchNode();
    auto conv = in->matchOutgoing();
    auto inter = conv->matchDst();
    auto relu = inter->matchOutgoing();
    auto x = relu->matchDst();
    auto pool = x->matchOutgoing();
    auto out = pool->matchDst();

    conv->matchRank(1);
    conv->matchValue(convSupported);
    relu->matchRank(1);
    relu->matchValue([](const ComputeOp &op) {
      if (op.tag() != ComputeOpKind::Activation) {
        return false;
      }
      const auto &func = op.activation().func;
      return func.kind() == ActivationFunctionKind::ReLU ||
             func.kind() == ActivationFunctionKind::LeakyReLU;
    });

    pool->matchRank(1);
    pool->matchValue([](const ComputeOp &op) -> bool {
      if (op.tag() != ComputeOpKind::Pool) {
        return false;
      }
      const auto &pool = op.pool();
      if (pool->func != PoolFunction::Max) {
        return false;
      }
      return pool->kernelSize.x == 2 && pool->kernelSize.y == 2 &&
             pool->padding.x == 0 && pool->padding.y == 0 &&
             pool->stride.x == 2 && pool->stride.y == 2;
    });

    in->matchValue(tensorSupported);
    out->matchValue([](const TensorInstance &tensor) -> bool {
      if (tensor.type != TensorDataType::Float16) {
        return false;
      }
      if (tensor.channels.isSymbolic()) {
        return false;
      }
      if (tensor.channels.constant() % 8 != 0) {
        return false;
      }
      if (tensor.storage != TensorStorage::StorageBuffer) {
        return false;
      }
      if (tensor.format != TensorFormat::SSBO_CHWC8 &&
          tensor.format != TensorFormat::SSBO_HWC) {
        return false;
      }
      return true;
    });

    m_conv_activation_maxpool_pattern =
        static_cast<uint32_t>(m_patternHandles.size());
    m_patternHandles.emplace_back(in, memory::nullopt, conv, relu, pool, x,
                                  out);
    m_capabilities.patterns.emplace_back(std::move(conv_relu_maxpool_pattern),
                                         std::move(in), std::move(out));
  }
}
bool DirectConvShaderCM::subpixel(
    unsigned int pattern,
    const memory::ConstGraph<TensorInstance, ComputeOp> &opGraph,
    const algorithm::ConstGraphMatch<TensorInstance, ComputeOp> &match) const {
  const auto &patternHandles = m_patternHandles[pattern];
  if (!patternHandles.upsample.has_value()) {
    return false;
  }
  const auto &conv = opGraph.get(match[patternHandles.conv]).conv();
  return conv->stride.x == 1 && conv->stride.y == 1;
}

std::size_t DirectConvShaderCM::parameterMemorySize(
    const memory::ConstGraph<TensorInstance, ComputeOp> &graph,
    unsigned int pattern,
    const algorithm::ConstGraphMatch<TensorInstance, ComputeOp> &match) const {
  const auto &convPattern = m_patternHandles[pattern].conv;
  memory::EdgeId convId = match[convPattern];
  const ComputeOp &op = graph.get(convId);
  assert(op.tag() == ComputeOpKind::Conv);
  const auto &conv = op.conv();
  std::size_t elemCount = conv->W->shape().elemCount();
  if (subpixel(pattern, graph, match)) {
    elemCount =
        4 * subpixel::phase_shape(conv->W->shape(), conv->padding).elemCount();
  }
  if (conv->B != nullptr) {
    elemCount += conv->B->shape();
  }
  return elemCount * memory::Dtype::F16.size();
}

memory::vector<unsigned int> DirectConvShaderCM::acceptMatch(
    [[maybe_unused]] const memory::ConstGraph<TensorInstance, ComputeOp>
        &opGraph,
    [[maybe_unused]] unsigned int pattern,
    [[maybe_unused]] const algorithm::ConstGraphMatch<TensorInstance, ComputeOp>
        &match) const {
  const auto &patternHandles = m_patternHandles[pattern];
  const auto &in = opGraph.get(match[patternHandles.in]);
  const auto &out = opGraph.get(match[patternHandles.out]);
  const auto &conv = opGraph.get(match[patternHandles.conv]).conv();

  if (in.channels.isSymbolic()) {
    return {};
  }
  if (out.channels.isSymbolic()) {
    return {};
  }

  const uint32_t C = static_cast<uint32_t>(in.channels.constant());
  const uint32_t K = static_cast<uint32_t>(out.channels.constant());
  assert(C == conv->W->shape().c);
  assert(K == conv->W->shape().k);
  const uint32_t R = conv->W->shape().r;
  const uint32_t S = conv->W->shape().s;

  std::vector<unsigned int> promissing;
  promissing.reserve(m_configs.size());
  for (unsigned int c = 0; c < m_configs.size(); ++c) {
    const auto &config = m_configs[c];

    static constexpr size_t KK_ASYNC_LIMIT = 3;
    static constexpr size_t MAX_CHANNEL_TILE_OVERALLOCATION = 2;
    static constexpr size_t MAX_KTILE_OVERALLOCATION = 2;

    // correctness policies.
    // maxpool220 invariant!
    if (pattern == m_conv_maxpool_pattern ||
        pattern == m_conv_activation_maxpool_pattern) {
      if (config.sg_m % 2 != 0) {
        continue;
      }
      if ((config.sg_m * config.wg_m) % 2 != 0) {
        continue;
      }
    }

    // safe policies that almost never prune best configurations.

    // GEMM loop iterations
    const uint32_t RSC =
        subpixel(pattern, opGraph, match)
            ? subpixel::phase_shape({S, R, C, K}, conv->padding).elemCount() / K
            : R * S * C;
    const uint32_t ktile = config.cm_k * config.sg_k;
    const uint32_t KK = (RSC + ktile - 1) / ktile;

    if (RSC * MAX_KTILE_OVERALLOCATION < ktile) {
      continue;
    }

    uint32_t ctile = config.cm_n * config.sg_n * config.wg_n;
    uint32_t channelDispatchSize = (K + ctile - 1) / ctile;
    if (channelDispatchSize > 1 && K <= 256) {
      continue;
    }

    if (RSC % config.cm_k == 0) {
      // It's defnitely posisble to find get perfect k-tiling
      if (RSC % ktile != 0) {
        continue;
      }
    } else {
      // most likely not possible to achieve perfect k-tiling.
      uint32_t wasted = ktile - (RSC % ktile);
      if (wasted > config.cm_k) {
        // NOTE: kind of assumptious
        // might run into cases where we generate no configs,
        // or only really shity sg_k = 1 configs
        continue;
      }
      // fmt::println("padding = {}", padding);
    }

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

    // POLICY: wgSize \in [128, 256]
    const uint32_t wgSize = config.wg_m * config.wg_n * config.subgroupSize;
    if (wgSize < 128 || wgSize > 512) {
      continue;
    }

    if (m_optimizationLevel <= 2) {

      if (KK < KK_ASYNC_LIMIT && config.async) {
        continue; // async doesn't make any sense here!
      }

      // k over allocation factor.

      uint32_t K_eff = std::max(K, config.cm_n);
      if (K_eff * MAX_CHANNEL_TILE_OVERALLOCATION < ctile) {
        continue;
      }

      // POLICY: RSC % ktile == 0
      // NOTE: Only apply if there exist at least one config which achieves
      // cm_k,
      //    which is implied by RSC % config.cm_k == 0, with sg_k = 1

      // POLICY: K % ctile == 0

      // POLICY: aspect ratio \in [1,2]
      const uint32_t xtile = config.cm_m;
      const uint32_t ytile = config.sg_m * config.wg_m;
      const float aspect =
          static_cast<float>(xtile) / static_cast<float>(ytile);
      const float eps = 0.001f;
      if (!((aspect + eps) >= 1 && (aspect - eps) <= 2)) {
        // continue;
      }

      // POLICY: tile pressure greater than 32K
      const uint32_t tile_pressue = config.cm_m * config.cm_k * config.cm_n *
                                    config.sg_m * config.sg_k * config.sg_n;
      if (tile_pressue < (1 << 15)) {
        // NOTE: Needs to be configured based on problem size!
        // continue;
      }
    }

    // fmt::println("{}x{}x{}   {}x{}x{}   {}x{} -> ({}) {}", config.cm_m,
    //              config.cm_k, config.cm_n, config.sg_m, config.sg_k,
    //              config.sg_n, config.wg_m, config.wg_n, tile_pressue,
    //              tile_pressue > (1 << 15));

    promissing.push_back(c);
  }
  // fmt::println("config count = {}", promissing.size());
  return promissing;
}

static spirv::GlslCompilerInstance direct_conv_cm_compile(
    spirv::GlslCompiler *compiler, const io::Path &srcPath,
    unsigned int subgroupSize, unsigned int C, unsigned int K,
    TensorFormat inputFormat, TensorFormat outputFormat,
    memory::optional<ActivationFunction> activationFunction,
    uint32_t scalingFactor, memory::uvec2 kernelSize, memory::uvec2 padding,
    memory::uvec2 stride, bool bias, bool maxpool220, bool subgroupControl,
    const DirectConvConfigCM &config,
    const memory::optional<memory::FilterShape> &subpixelShape,
    //
    memory::FilterLayout *out_filterLayout,
    memory::BiasLayout *out_biasLayout) {
  auto shader = compiler->read(srcPath);
  if (C % 8 == 0) {
    shader.define("istype", "uvec4");
    shader.define("ISTYPE_SIZE", 16);
  } else {
    shader.define("istype", "uint16_t");
    shader.define("ISTYPE_SIZE", 2);
  }

  if (K % 8 == 0) {
    shader.define("ostype", "uvec4");
    shader.define("OSTYPE_SIZE", 16);
  } else {
    shader.define("ostype", "uint16_t");
    shader.define("OSTYPE_SIZE", 2);
  }

  if (inputFormat == TensorFormat::SSBO_HWC && C % 8 == 0) {
    shader.define("IN_LAYOUT_HWC8");
  } else if (inputFormat == TensorFormat::SSBO_HWC && C % 8 != 0) {
    shader.define("IN_LAYOUT_HWC");
  } else if (inputFormat == TensorFormat::SSBO_CHWC8) {
    shader.define("IN_LAYOUT_CHWC8");
  } else {
    diag::invalid_state();
  }

  if (outputFormat == TensorFormat::SSBO_HWC && K % 8 == 0) {
    shader.define("OUT_LAYOUT_HWC8");
  } else if (outputFormat == TensorFormat::SSBO_HWC && K % 8 != 0) {
    shader.define("OUT_LAYOUT_HWC");
  } else if (outputFormat == TensorFormat::SSBO_CHWC8) {
    shader.define("OUT_LAYOUT_CHWC8");
  } else {
    diag::invalid_state();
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
    case ActivationFunctionKind::Swish:
      diag::invalid_state();
      break;
    }
  } else {
    shader.define("ACTIVATION_NONE");
  }

  shader.define("SCALING_FACTOR", scalingFactor);
  if (maxpool220) {
    shader.define("MAXPOOL220");
  } else {
    shader.define("NMAXPOOL220");
  }

  memory::FilterLayout filterLayout = memory::FilterLayout::RSCK;
  if ((C % config.cm_k == 0) && ((config.cm_k == 8) || (config.cm_k == 16))) {
    if (config.cm_k == 8) {
      filterLayout = memory::FilterLayout::RSCKC8;
      shader.define("FILTER_LAYOUT_RSCKC8");
      shader.define("fstype", "uvec4");
      shader.define("FSTYPE_SIZE", 16);
    } else if (config.cm_k == 16) {
      filterLayout = memory::FilterLayout::RSCKC16;
      shader.define("FILTER_LAYOUT_RSCKC16");
      shader.define("fstype", "uvec4");
      shader.define("FSTYPE_SIZE", 16);
    } else {
      diag::invalid_state();
    }
  } else if (K % config.cm_n == 0 && (config.cm_n == 8 || config.cm_n == 16)) {
    if (config.cm_n == 8) {
      filterLayout = memory::FilterLayout::KRSCK8;
      shader.define("FILTER_LAYOUT_KRSCK8");
      shader.define("fstype", "uvec4");
      shader.define("FSTYPE_SIZE", 16);
    } else if (config.cm_n == 16) {
      filterLayout = memory::FilterLayout::KRSCK16;
      shader.define("FILTER_LAYOUT_KRSCK16");
      shader.define("fstype", "uvec4");
      shader.define("FSTYPE_SIZE", 16);
    } else {
      diag::invalid_state();
    }
  } else {
    filterLayout = memory::FilterLayout::RSCK;
    shader.define("FILTER_LAYOUT_RSCK");
    shader.define("fstype", "uint16_t");
    shader.define("FSTYPE_SIZE", 2);
  }
  if (config.async) {
    shader.define("ASYNC_READ");
  } else {
    shader.define("NASYNC_READ");
  }
  *out_filterLayout = filterLayout;

  if (subpixelShape) {
    const memory::FilterDescriptor phaseDesc{*subpixelShape, filterLayout,
                                             memory::Dtype::F16};
    const std::size_t fstypeSize = filterLayout.isVectorized() ? 16 : 2;
    shader.define("SUBPIXEL");
    shader.define("SUBPIXEL_TAPS_X", subpixelShape->s);
    shader.define("SUBPIXEL_TAPS_Y", subpixelShape->r);
    shader.define("FILTER_PHASE_SIZE", phaseDesc.byteSize() / fstypeSize);
  }
  // if (in.channels >= 128 || out.channels >= 128) {
  // } else {
  //   shader.define("NASYNC_READ");
  // }

  shader.define("atype", "float16_t");
  shader.define("ATYPE_SIZE", 2);
  shader.define("IN_CH", C);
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
  shader.define("SG_K", config.sg_k);
  shader.define("SG_N", config.sg_n);

  shader.define("WG_M", config.wg_m);
  shader.define("WG_N", config.wg_n);

  shader.define("CM_M", config.cm_m);
  shader.define("CM_K", config.cm_k);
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

void DirectConvShaderCM::implement(
    OpImpl &impl, const memory::ConstGraph<TensorInstance, ComputeOp> &opGraph,
    [[maybe_unused]] unsigned int pattern, unsigned int configKey,
    [[maybe_unused]] const algorithm::ConstGraphMatch<TensorInstance, ComputeOp>
        &match,
    SymGraph &symGraph) const {
  const DirectConvConfigCM &config = m_configs[configKey];

  const auto &patternHandles = m_patternHandles[pattern];
  memory::EdgeId convId = match[patternHandles.conv];
  memory::NodeId inId = match[patternHandles.in];
  memory::NodeId outId = match[patternHandles.out];
  memory::NodeId convOutId = match[patternHandles.conv_out];
  const ComputeOp &op = opGraph.get(convId);
  const auto &in = opGraph.get(inId);
  const auto &out = opGraph.get(outId);
  const auto &convOut = opGraph.get(convOutId);
  assert(op.tag() == ComputeOpKind::Conv);
  assert(in.channels.isConstant());
  assert(out.channels.isConstant());
  const ComputeOpConv &conv = op.conv();
  uint32_t C = static_cast<uint32_t>(in.channels.constant());
  uint32_t K = static_cast<uint32_t>(out.channels.constant());
  const Sym outW = convOut.width;
  const Sym outH = convOut.height;

  memory::optional<ActivationFunction> activationFunction;

  if (patternHandles.relu.has_value()) {
    activationFunction =
        opGraph.get(match[*patternHandles.relu]).activation().func;
  }

  uint32_t scalingFactor = 1;

  if (patternHandles.upsample.has_value()) {
    scalingFactor =
        opGraph.get(match[*patternHandles.upsample]).upsample().scalingFactor;
  }
  const bool maxpool220 = pattern == m_conv_maxpool_pattern ||
                          pattern == m_conv_activation_maxpool_pattern;

  if (maxpool220) {
    assert(patternHandles.maxpool.has_value());
    [[maybe_unused]] const auto &pool =
        opGraph.get(match[*patternHandles.maxpool]).pool();
    assert(pool->kernelSize.x == 2);
    assert(pool->kernelSize.y == 2);
    assert(pool->padding.x == 0);
    assert(pool->padding.y == 0);
    assert(pool->stride.x == 2);
    assert(pool->stride.y == 2);

    assert(convOut.channels.constant() % 8 == 0);

    assert(symGraph.mul(out.width, 2) == outW);
    assert(symGraph.mul(out.height, 2) == outH);

    assert(config.sg_m % 2 == 0);
    assert((config.sg_m * config.wg_m) % 2 == 0);
  }

  memory::optional<memory::FilterShape> subpixelShape;
  if (subpixel(pattern, opGraph, match)) {
    subpixelShape = subpixel::phase_shape(conv->W->shape(), conv->padding);
  }

  memory::FilterLayout filterLayout = memory::FilterLayout::KCRS;
  memory::BiasLayout biasLayout = memory::BiasLayout::C;
  auto shader = direct_conv_cm_compile(
      m_compiler, m_srcPath, config.subgroupSize, C, K, in.format, out.format,
      activationFunction, scalingFactor,
      memory::uvec2(conv->W->shape().r, conv->W->shape().s), conv->padding,
      conv->stride, conv->B != nullptr, maxpool220, m_subgroupControl, config,
      subpixelShape, //
      &filterLayout, &biasLayout);

  std::uint32_t ctile = config.cm_n * config.sg_n * config.wg_n;
  std::uint32_t xtile = config.cm_m;
  std::uint32_t ytile = config.sg_m * config.wg_m;

  Sym workgroupCountX = symGraph.cdiv(out.channels, ctile, false, false);
  Sym workgroupCountY = symGraph.cdiv(outW, xtile, false, false);
  Sym workgroupCountZ = symGraph.cdiv(outH, ytile, false, false);
  if (subpixelShape) {
    // one workgroup per output phase and tile of that phase
    workgroupCountY =
        symGraph.mul(symGraph.cdiv(symGraph.cdiv(outW, 2, false, false), xtile,
                                   false, false),
                     2);
    workgroupCountZ =
        symGraph.mul(symGraph.cdiv(symGraph.cdiv(outH, 2, false, false), ytile,
                                   false, false),
                     2);
  }

  auto dispatch = impl.registerDispatch(std::move(shader), workgroupCountX,
                                        workgroupCountY, workgroupCountZ);
  dispatch.setFixedSubgroupSize(config.subgroupSize);

  const memory::FilterShape filterShape =
      subpixelShape ? *subpixelShape : conv->W->shape();
  const std::size_t filterSize = (subpixelShape ? 4 : 1) *
                                 filterLayout.size(filterShape) *
                                 memory::Dtype::F16.size();
  TensorId weightTensorId = impl.createParameter(
      filterSize, TensorDataType::Float16, TensorStorage::StorageBuffer,
      TensorFormat::Optimal,
      [W = conv->W, filterLayout, subpixelShape,
       padding = conv->padding]() -> std::vector<std::byte> {
        if (subpixelShape) {
          return subpixel::pack(
              *W, padding, {*subpixelShape, filterLayout, memory::Dtype::F16},
              0);
        }
        memory::FilterTensor filter{
            {W->shape(), filterLayout, memory::Dtype::F16}, W->const_view()};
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

  dispatch.addBinding("INPUT_SET", "INPUT_BINDING", Access::ReadOnly, inId);
  dispatch.addBinding("OUTPUT_SET", "OUTPUT_BINDING", Access::WriteOnly, outId);
  dispatch.addParamBinding("FILTER_SET", "FILTER_BINDING", weightTensorId);
  if (biasTensorId) {
    dispatch.addParamBinding("BIAS_SET", "BIAS_BINDING", *biasTensorId);
  }

  const Sym inW = symGraph.mul(in.width, scalingFactor);
  const Sym inH = symGraph.mul(in.height, scalingFactor);
  dispatch.addPushConstant(PushConstant::Dynamic(inW, memory::Dtype::U32));
  dispatch.addPushConstant(PushConstant::Dynamic(inH, memory::Dtype::U32));
  dispatch.addPushConstant(PushConstant::Dynamic(outW, memory::Dtype::U32));
  dispatch.addPushConstant(PushConstant::Dynamic(outH, memory::Dtype::U32));

  Sym inreads =
      symGraph.mul(symGraph.mul(in.width, in.height), C * size_of(in.type));

  size_t wreads = filterSize + (conv->B ? conv->B->byteSize() : 0ull);

  Sym reads = symGraph.add(wreads, inreads);

  Sym writes =
      symGraph.mul(symGraph.mul(out.width, out.height), K * size_of(out.type));

  dispatch.setMemoryReads(reads);
  dispatch.setMemoryWrites(writes);

  Sym flops =
      symGraph.mul(symGraph.mul(outW, outH), 2ull * filterShape.elemCount());
  dispatch.setFlops(flops);

  if (scalingFactor == 1) {
    if (activationFunction) {
      if (maxpool220) {
        switch (activationFunction->kind()) {
        case ActivationFunctionKind::ReLU:
          dispatch.setOperation(fmt::format(
              "maxpool2x2(relu(conv2d(x,kernel_size=({},{}),bias={},stride=({},"
              "{}),padding=({},{}),dialation=(1,1))))",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x,
              conv->padding.y));
          break;
        case ActivationFunctionKind::LeakyReLU:
          dispatch.setOperation(fmt::format(
              "maxpool2x2(leaky_relu(conv2d(x,kernel_size=({},{}),bias={},"
              "stride=({},"
              "{}),padding=({},{}),dialation=(1,1)),beta={}))",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y,
              activationFunction->leaky_relu().alpha));
          break;
        case ActivationFunctionKind::SiLU:
          dispatch.setOperation(fmt::format(
              "maxpool2x2(silu(conv2d(x,kernel_size=({},{}),bias={},stride=({},"
              "{}),padding=({},{}),dialation=(1,1))))",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x,
              conv->padding.y));
          break;
        case ActivationFunctionKind::Swish:
          dispatch.setOperation(fmt::format(
              "maxpool2x2(swish(conv2d(x,kernel_size=({},{}),bias={},stride=({}"
              ","
              "{}),padding=({},{}),dialation=(1,1)),beta={}))",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y,
              activationFunction->swish().beta));
          break;
        }
      } else {
        switch (activationFunction->kind()) {
        case ActivationFunctionKind::ReLU:
          dispatch.setOperation(fmt::format(
              "relu(conv2d(x,kernel_size=({},{}),bias={},stride=({},"
              "{}),padding=({},{}),dialation=(1,1)))",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x,
              conv->padding.y));
          break;
        case ActivationFunctionKind::LeakyReLU:
          dispatch.setOperation(fmt::format(
              "leaky_relu(conv2d(x,kernel_size=({},{}),bias={},stride=({},"
              "{}),padding=({},{}),dialation=(1,1)),beta={})",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y,
              activationFunction->leaky_relu().alpha));
          break;
        case ActivationFunctionKind::SiLU:
          dispatch.setOperation(fmt::format(
              "silu(conv2d(x,kernel_size=({},{}),bias={},stride=({},"
              "{}),padding=({},{}),dialation=(1,1)))",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x,
              conv->padding.y));
          break;
        case ActivationFunctionKind::Swish:
          dispatch.setOperation(fmt::format(
              "swish(conv2d(x,kernel_size=({},{}),bias={},stride=({},"
              "{}),padding=({},{}),dialation=(1,1)),beta={})",
              conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
              conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y,
              activationFunction->swish().beta));
          break;
        }
      }
    } else {
      if (maxpool220) {
        dispatch.setOperation(fmt::format(
            "maxpool2x2(conv2d(x,kernel_size=({},{}),bias={},stride=({},"

            "{}),padding=({},{}),dialation=(1,1)))",
            conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
            conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y));
      } else {
        dispatch.setOperation(fmt::format(
            "conv2d(x,kernel_size=({},{}),bias={},stride=({},"
            "{}),padding=({},{}),dialation=(1,1))",
            conv->W->shape().s, conv->W->shape().r, conv->B != nullptr,
            conv->stride.x, conv->stride.y, conv->padding.x, conv->padding.y));
      }
    }
  } else {
    assert(!maxpool220);
    if (activationFunction) {
      switch (activationFunction->kind()) {
      case ActivationFunctionKind::ReLU:
        dispatch.setOperation(
            fmt::format("relu(conv2d(upsample(x,mode=nearest,scaling_factor={})"
                        ",kernel_size=({},{}),bias={},stride=({},"
                        "{}),padding=({},{}),dialation=(1,1)))",
                        scalingFactor, conv->W->shape().s, conv->W->shape().r,
                        conv->B != nullptr, conv->stride.x, conv->stride.y,
                        conv->padding.x, conv->padding.y));
        break;
      case ActivationFunctionKind::LeakyReLU:
        dispatch.setOperation(fmt::format(
            "leaky_relu(conv2d(upsample(x,mode=nearest,scaling_factor={}),"
            "kernel_size=({},{}),bias={},stride=({},"
            "{}),padding=({},{}),dialation=(1,1)),beta={})",
            scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y, activationFunction->leaky_relu().alpha));
        break;
      case ActivationFunctionKind::SiLU:
        dispatch.setOperation(
            fmt::format("silu(conv2d(upsample(x,mode=nearest,scaling_factor={})"
                        ",kernel_size=({},{}),bias={},stride=({},"
                        "{}),padding=({},{}),dialation=(1,1)))",
                        scalingFactor, conv->W->shape().s, conv->W->shape().r,
                        conv->B != nullptr, conv->stride.x, conv->stride.y,
                        conv->padding.x, conv->padding.y));
        break;
      case ActivationFunctionKind::Swish:
        dispatch.setOperation(fmt::format(
            "swish(conv2d(upsample(x,mode=nearest,scaling_factor={}),kernel_"
            "size=({},{}),bias={},stride=({},"
            "{}),padding=({},{}),dialation=(1,1)),beta={})",
            scalingFactor, conv->W->shape().s, conv->W->shape().r,
            conv->B != nullptr, conv->stride.x, conv->stride.y, conv->padding.x,
            conv->padding.y, activationFunction->swish().beta));
        break;
      }
    } else {
      dispatch.setOperation(
          fmt::format("conv2d(upsample(x,mode=nearest,scaling_factor={}),"
                      "kernel_size=({},{}),bias={},stride=({},"
                      "{}),padding=({},{}),dialation=(1,1))",
                      scalingFactor, conv->W->shape().s, conv->W->shape().r,
                      conv->B != nullptr, conv->stride.x, conv->stride.y,
                      conv->padding.x, conv->padding.y));
    }
  }

  dispatch.useCoopmatShape(CoopmatShape{
      .M = config.cm_m,
      .N = config.cm_n,
      .K = config.cm_k,
      .atype = memory::Dtype::F16,
      .btype = memory::Dtype::F16,
      .ctype = memory::Dtype::F16,
      .acctype = memory::Dtype::F16,
      .saturatingAccumulation = true,
      .subgroupScope = true,
  });
  {
    const uint32_t sh_a_size =
        (config.wg_m * config.cm_m * config.cm_k * config.sg_k * config.sg_m) *
        2;
    const uint32_t sh_b_size =
        (config.wg_n * config.cm_k * config.cm_n * config.sg_k * config.sg_n) *
        2;
    const uint32_t sh_out_size = config.wg_m * config.wg_n * config.sg_m *
                                 config.sg_n * config.cm_m * config.cm_n * 2;
    const uint32_t sh_size = std::max(sh_a_size + sh_b_size, sh_out_size);
    dispatch.setSharedMemory(sh_size);
  }

  // dispatch.usesCoopmat(true);
  dispatch.setName(name());
  dispatch.setSourcePath(m_srcPath);

  dispatch.setConfig(fmt::format("CM_M={}#CM_K={}#CM_N={}#SG_M={}#SG_K={}#SG_N="
                                 "{}#WG_M={}#WG_N={}#ASYNC={}",
                                 config.cm_m, config.cm_k, config.cm_n,
                                 config.sg_m, config.sg_k, config.sg_n,
                                 config.wg_m, config.wg_n, config.async));
}

memory::string DirectConvShaderCM::name() const { return "direct-conv-cm"; }
} // namespace denox::compiler::shaders
