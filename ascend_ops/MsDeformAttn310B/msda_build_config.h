#pragma once

#include <cstdint>

// Defaults match the locked 4-scale DINO kernel:
// heads=8, levels=4, points=4, MAX_SAMPLES=128, QTILE=15.
#ifndef MSDA_NUM_LEVELS
#define MSDA_NUM_LEVELS 4
#endif
#ifndef MSDA_NUM_HEADS
#define MSDA_NUM_HEADS 8
#endif
#ifndef MSDA_NUM_POINTS
#define MSDA_NUM_POINTS 4
#endif

constexpr int32_t MsdaAlignUp(int32_t x, int32_t a)
{
    return ((x + a - 1) / a) * a;
}

static constexpr int32_t MSDA_CFG_LEVELS = MSDA_NUM_LEVELS;
static constexpr int32_t MSDA_CFG_HEADS = MSDA_NUM_HEADS;
static constexpr int32_t MSDA_CFG_POINTS = MSDA_NUM_POINTS;
static constexpr int32_t MSDA_CFG_SAMPLES = MSDA_CFG_HEADS * MSDA_CFG_LEVELS * MSDA_CFG_POINTS;
static constexpr int32_t MSDA_CFG_SAMPLES_PER_HEAD = MSDA_CFG_LEVELS * MSDA_CFG_POINTS;
static constexpr int32_t MSDA_TARGET_TILE_SAMPLES = 1920;
static constexpr int32_t MSDA_CFG_QTILE =
    MSDA_CFG_SAMPLES > 0 ? (MSDA_TARGET_TILE_SAMPLES / MSDA_CFG_SAMPLES) : 0;
static constexpr int32_t MSDA_CFG_TILE_SAMPLES = MSDA_CFG_QTILE * MSDA_CFG_SAMPLES;
static constexpr int32_t MSDA_CFG_SAMPLE_ALIGN = MsdaAlignUp(MSDA_CFG_TILE_SAMPLES, 8);
static constexpr int32_t MSDA_CFG_MASK_BYTES =
    MsdaAlignUp(MSDA_CFG_SAMPLE_ALIGN / 8, 32);
static constexpr int32_t MSDA_CFG_GATHER_CHUNK = MSDA_CFG_SAMPLES_PER_HEAD;
static constexpr int32_t MSDA_CFG_WEIGHT_EXP_HEAD =
    MSDA_CFG_SAMPLES_PER_HEAD > 16 ? MSDA_CFG_SAMPLES_PER_HEAD : 16;
static constexpr int32_t MSDA_UB_LIMIT = 253952;
