#pragma once
#include <cstdint>

struct MsDeformAttn310BTilingData {
    int32_t batch;
    int32_t spatialSize;
    int32_t numHeads;
    int32_t channels;
    int32_t channelsAlign;
    int32_t numQueries;
    int32_t numLevels;
    int32_t numPoints;
    int32_t numCores;
    int32_t queriesPerCore;
    int32_t locFp16;
    int32_t attnFp16;
};
