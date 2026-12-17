#pragma once

#include <inttypes.h>
#include <stddef.h>

enum DenoxDtype {
  DENOX_INVALID_DTYPE,
  DENOX_DTYPE_AUTO,
  DENOX_DTYPE_F16,
  DENOX_DTYPE_F32,
  DENOX_DTYPE_F64,
  DENOX_DTYPE_U32,
  DENOX_DTYPE_I32,
  DENOX_DTYPE_U64,
  DENOX_DTYPE_I64,
};

enum DenoxApiVersion {
  DENOX_VULKAN_1_0,
  DENOX_VULKAN_1_1,
  DENOX_VULKAN_1_2,
  DENOX_VULKAN_1_3,
  DENOX_VULKAN_1_4,
};

enum DenoxFormat {
  DENOX_OPTIMAL,
  DENOX_HWC,
  DENOX_CHW,
  DENOX_CHWC8,
};

typedef struct {
  bool coopmat;
  bool memcat;
  bool fusion;
} DenoxFeatures;

typedef struct {
  uint32_t inputPolicy;
  uint32_t outputPolicy;
  uint32_t paramPolicy;
  uint32_t readPolicy;
  uint32_t writePolicy;
} DenoxDescriptorPolicies;

typedef struct {
  const char *name;
  uint32_t specialization; // 0 means dynamic
} DenoxSymbolSpec;

typedef struct {
  const char *pName;  // <name>
  DenoxFormat format; // --format <name>=
  DenoxDtype dtype;   // --dtype <name>=
  DenoxSymbolSpec
      *heightSymbol; // --shape
                     // <name>=<height-symbol>:<width-symbol>,<channels-symbol>
  DenoxSymbolSpec *widthSymbol;
  DenoxSymbolSpec *channelSymbol;
} DenoxInterfaceTensorDescriptor;

typedef struct {
  bool debugInfo;            // --spirv-debug-info
  bool nonSemanticDebugInfo; // --spirv-non-semantic-debug-info
  bool optimize;             // --spirv-optimize
} DenoxSpirvOptions;

typedef struct {
  bool quite;                 // --quite
  bool verbose;               // --verbose
  uint32_t optimizationLevel; // --opt,--optimization-level
  size_t maxSearchStates;     // --max-search-states
  uint32_t jobs;              // -j,--jobs
} DenoxOptions;

typedef struct {
  uint32_t minSamples;          // --min-samples
  uint32_t maxSamples;          // --max-samples
  float maxRelativeError;       // --relative-error
  uint32_t batchSize;           // --batch-size
  const char *pTimingCachePath; // --db
} DenoxBenchOptions;

typedef struct {
  const void *pOnnx; // <ONNX>
  size_t onnxSize;   // size of onnx in bytes.

  // NOTE: nullptr -> default
  const char *pDeviceName; // vulkan device name (may be a glob reggex)
  DenoxOptions *pOptions;
  DenoxDescriptorPolicies *pDescriptorPolicy;
  DenoxFeatures *pFeatures;
  DenoxSpirvOptions *pSpirvOptions;

  uint32_t interfaceCount;
  DenoxInterfaceTensorDescriptor *pInterfaces;

  uint32_t assumptionCount;
  DenoxSymbolSpec *pAssumption;

  DenoxBenchOptions *pBenchOptions;
} DenoxCompileInfo;

typedef void (*DenoxPFNwrite)(void* pUser, void* pDnx, size_t dnxSize);

extern "C" int denox_compile(DenoxCompileInfo *info, void* pUser, DenoxPFNwrite write);
