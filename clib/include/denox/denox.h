#pragma once

#include <inttypes.h>
#include <stddef.h>

enum DenoxDtype {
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
  // A is MxK
  // B is KxN
  // C is MxN
  // C = A * B + C (multiply accumulate)
  uint32_t M;
  uint32_t N;
  uint32_t K;
  DenoxDtype atype;
  DenoxDtype btype;
  DenoxDtype ctype;
  DenoxDtype acctype;
  bool saturatingAccumulation;
  bool subgroupScope;
} DenoxCoopmatShape;

typedef struct {
  uint32_t shapeCount;
  DenoxCoopmatShape *pShapes;
} DenoxCoopmatProperties;

typedef struct {
  bool vmm;
  bool vmmDeviceScope;
} DenoxMemoryModelProperties;

typedef struct {
  uint32_t maxComputeWorkGroupCount[3];
  uint32_t maxComputeWorkGroupSize[3];
  uint32_t maxComputeWorkGroupInvocations;
  uint32_t maxComputeSharedMemory;
  uint32_t maxPushConstantSize;
} DenoxResourceLimits;

typedef struct {
  uint32_t supportedSubgroupSizesCount;
  uint32_t *pSupportedSubgroupSizes;
  uint32_t maxComputeWorkgroupSubgroups;
} DenoxSubgroupControlProperties;

typedef struct {
  uint32_t subgroupSize;
  bool supportsBasicOps;
  bool supportsVoteOps;
  bool supportsArithmeticOps;
  bool supportsBallotOps;
  bool supportsShuffleOps;
  bool supportsShuffleRelativeOps;
  DenoxSubgroupControlProperties controlProperties;
} DenoxSubgroupProperties;

typedef struct {
  bool storageBuffer8BitAccess;
  bool storageBuffer16BitAccess;
  bool float16;
  bool int8;
  bool globalInt64Atomic;
  bool sharedInt64Atomic;
  bool supportsFloatControl;
} DenoxTypeSupport;

typedef struct {
  DenoxApiVersion apiVersion;
  const char *pName;
  DenoxResourceLimits *limits;
  DenoxSubgroupProperties *subgroup;
  DenoxMemoryModelProperties *memoryModel;
  DenoxCoopmatProperties *coopmat;
} DenoxDeviceInfo;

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
  const char *pName;
  DenoxFormat format;
  DenoxDtype dtype;
  DenoxSymbolSpec *heightSymbol;
  DenoxSymbolSpec *widthSymbol;
  DenoxSymbolSpec *channelSymbol;
} DenoxInterfaceTensorDescriptor;

typedef struct {
  bool debugInfo;
  bool nonSemanticDebugInfo;
  bool optimize;
} DenoxSpirvOptions;

typedef struct {
  unsigned int dnxVersion;
  bool debugInfo;
  bool quite;
  bool verbose;
  uint32_t optimizationLevel;
  size_t maxSearchStates;
  uint32_t jobs;
} DenoxOptions;

typedef struct {
  uint32_t minSamples;
  uint32_t maxSamples;
  float maxRelativeError;
  bool checkpoint;
  uint32_t batchSize;
} DenoxBenchOptions;

typedef struct {
  void *vkInstance;
  void *vkPhysicalDevice;
  void *vkDevive;
  uint32_t queueFamily;
  void *vkQueue;
  void *vmaAllocator;
  const char *pTimingCachePath; // --db
} DenoxVkContext;

typedef struct {
  void *pOnnx;
  size_t onnxSize;
  DenoxOptions *pOptions;
  DenoxDeviceInfo *pDeviceInfo;
  DenoxVkContext *pVkContext;
  DenoxDescriptorPolicies *pDescriptorPolicy;
  DenoxFeatures *pFeatures;
  DenoxSpirvOptions *pSpirvOptions;
  uint32_t interfaceCount;
  DenoxInterfaceTensorDescriptor *pInterfaces;
  uint32_t assumptionCount;
  DenoxSymbolSpec *pAssumption;
  DenoxBenchOptions *pBenchOptions;
} DenoxCompileInfo;

extern "C" void denox_compile(DenoxCompileInfo *info, void **ppDnx,
                              size_t *pSize);
extern "C" void denox_free_dnx();
