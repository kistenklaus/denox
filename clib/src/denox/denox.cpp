
#include "denox/denox.h"
#include "denox/common/TensorFormat.hpp"
#include "denox/compiler/Options.hpp"
#include "denox/db/Db.hpp"
#include "denox/device_info/ApiVersion.hpp"
#include "denox/device_info/query/query_driver_device_info.hpp"
#include "denox/diag/logging.hpp"
#include "denox/diag/unreachable.hpp"
#include "denox/runtime/context.hpp"
#include "denox/spirv/ShaderDebugInfoLevel.hpp"
#include <denox/compiler/compile.hpp>
#include <denox/memory/container/span.hpp>
#include <iostream>

using namespace denox;

static TensorFormat format_from_abi(DenoxFormat format) {
  switch (format) {
  case DENOX_OPTIMAL:
    return TensorFormat::Optimal;
  case DENOX_HWC:
    return TensorFormat::SSBO_HWC;
  case DENOX_CHW:
    return TensorFormat::SSBO_CHW;
  case DENOX_CHWC8:
    return TensorFormat::SSBO_CHWC8;
  default:
    diag::unreachable();
  }
}

static std::optional<TensorDataType> tensor_dtype_from_abi(DenoxDtype dtype) {
  switch (dtype) {
  case DENOX_INVALID_DTYPE:
    return std::nullopt;
  case DENOX_DTYPE_AUTO:
    return TensorDataType::Auto;
  case DENOX_DTYPE_F16:
    return TensorDataType::Float16;
  case DENOX_DTYPE_F32:
    return TensorDataType::Float32;
  case DENOX_DTYPE_F64:
    return TensorDataType::Float64;
  case DENOX_DTYPE_U32:
  case DENOX_DTYPE_I32:
  case DENOX_DTYPE_U64:
  case DENOX_DTYPE_I64:
    return std::nullopt;
  default:
    diag::unreachable();
  }
}

int denox_compile(DenoxCompileInfo *info, void *pUser, DenoxPFNwrite write) {

  auto loglev = diag::LogLevel::Info;
  if (info->pOptions && info->pOptions->quite) {
    loglev = diag::LogLevel::Quite;
  } else if (info->pOptions && info->pOptions->verbose) {
    loglev = diag::LogLevel::Verbose;
  }

  diag::Logger logger{"denox-clib", true, diag::LogLevel::Info};

  std::span<const std::byte> onnx{static_cast<const std::byte *>(info->pOnnx),
                                  info->onnxSize};

  memory::optional<Db> db;
  if (info->pBenchOptions && info->pBenchOptions->pTimingCachePath) {
    db = Db::open(io::Path(info->pBenchOptions->pTimingCachePath));
  }

  denox::ApiVersion apiVersion = denox::ApiVersion::VULKAN_1_4;

  auto ctx = runtime::Context::make(info->pDeviceName, apiVersion);

  compiler::CompileOptions opt{};
  opt.dnxVersion = 0;
  if (info->pFeatures) {
    auto *pf = info->pFeatures;
    opt.features.coopmat = pf->coopmat;
    opt.features.enableImplicitConcat = pf->memcat;
    opt.features.enableConvReluFusion = pf->fusion;
    opt.features.enableConcatConvFusion = pf->fusion;
    opt.features.enableUpsampleConvFusion = pf->fusion;
    opt.features.enableConvMaxPoolFusion = pf->fusion;
  }

  if (info->pSpirvOptions) {
    auto *ps = info->pSpirvOptions;
    if (ps->debugInfo && ps->nonSemanticDebugInfo) {
      opt.spirv.debugInfo =
          spirv::SpirvDebugInfoLevel::ForceNonSemanticDebugInfo;
    } else if (ps->debugInfo) {
      opt.spirv.debugInfo = spirv::SpirvDebugInfoLevel::Enable;
    } else {
      opt.spirv.debugInfo = spirv::SpirvDebugInfoLevel::Strip;
    }
    opt.spirv.optimize = ps->optimize;
  }

  opt.deviceInfo = query_driver_device_info(
      ctx->vkInstance(), ctx->vkPhysicalDevice(), apiVersion);

  for (uint32_t i = 0; i < info->interfaceCount; ++i) {
    assert(info->pInterfaces);
    auto *interface = info->pInterfaces + i;
    auto dtype = tensor_dtype_from_abi(interface->dtype);
    if (!dtype.has_value()) {
      std::cerr << "Invalid interface tensor descriptor dtype" << std::endl;
      return -1;
    }

    std::optional<std::string> heightValueName;
    std::optional<uint32_t> height;
    if (interface->heightSymbol) {
      auto *symSpec = interface->heightSymbol;
      if (symSpec->name) {
        heightValueName.emplace(symSpec->name);
      }
      if (symSpec->specialization) {
        height.emplace(symSpec->specialization);
      }
    }

    std::optional<std::string> widthValueName;
    std::optional<uint32_t> width;
    if (interface->widthSymbol) {
      auto *symSpec = interface->widthSymbol;
      if (symSpec->name) {
        widthValueName.emplace(symSpec->name);
      }
      if (symSpec->specialization) {
        width.emplace(symSpec->specialization);
      }
    }

    std::optional<std::string> channelValueName;
    std::optional<uint32_t> channels;
    if (interface->channelSymbol) {
      auto *symSpec = interface->channelSymbol;
      if (symSpec->name) {
        channelValueName.emplace(symSpec->name);
      }
      if (symSpec->specialization) {
        channels.emplace(symSpec->specialization);
      }
    }

    opt.interfaceDescriptors.push_back(compiler::InterfaceTensorDescriptor{
        .name = interface->pName,
        .format = format_from_abi(interface->format),
        .storage = TensorStorage::StorageBuffer,
        .dtype = *dtype,
        .heightValueName = heightValueName,
        .height = height,
        .widthValueName = widthValueName,
        .width = width,
        .channelValueName = channelValueName,
        .channels = channels,
    });
  }

  if (info->pDescriptorPolicy) {
    auto *set = info->pDescriptorPolicy;
    opt.descriptorPolicies.inputPolicy.set = set->inputPolicy;
    opt.descriptorPolicies.outputPolicy.set = set->outputPolicy;
    opt.descriptorPolicies.paramPolicy.set = set->paramPolicy;
    opt.descriptorPolicies.readPolicy.set = set->readPolicy;
    opt.descriptorPolicies.writePolicy.set = set->writePolicy;
  }

  for (uint32_t i = 0; i < info->assumptionCount; ++i) {
    auto *assume = info->pAssumption + i;
    opt.assumptions.valueAssumptions.push_back(ValueSpec{
        .name = std::string{assume->name},
        .value = int64_t(assume->specialization),
    });
  }

  if (info->pOptions) {
    auto *options = info->pOptions;
    opt.optimizationLevel = options->optimizationLevel;
    opt.maxSearchStates = options->maxSearchStates;
    opt.jobs = options->jobs;
    opt.benchOptions.jobs = options->jobs;
  }

  if (info->pBenchOptions) {
    auto *bench = info->pBenchOptions;
    opt.benchOptions.minSamples = bench->minSamples;
    opt.benchOptions.maxSamples = bench->maxSamples;
    opt.benchOptions.maxRelativeError = bench->maxRelativeError;
    opt.benchOptions.batchSize = bench->batchSize;
  }

  auto output = compile(onnx, db, ctx, opt, logger);
  write(pUser, output.data(), output.size());
  return 0;
}
