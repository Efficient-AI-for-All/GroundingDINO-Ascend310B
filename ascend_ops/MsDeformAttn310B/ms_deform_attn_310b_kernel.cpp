#include "kernel_operator.h"
#include "ms_deform_attn_310b_tiling.h"
#include "msda_build_config.h"

using namespace AscendC;

constexpr int32_t MAX_LEVELS = 8;
constexpr int32_t MAX_HEADS = 16;
constexpr int32_t MAX_C = 32;
constexpr int32_t MAX_SAMPLES = MSDA_CFG_SAMPLES;
constexpr int32_t QTILE = MSDA_CFG_QTILE;
static_assert(MSDA_CFG_LEVELS >= 1 && MSDA_CFG_LEVELS <= MAX_LEVELS, "MSDA_NUM_LEVELS out of range");
static_assert(MSDA_CFG_HEADS >= 1 && MSDA_CFG_HEADS <= MAX_HEADS, "MSDA_NUM_HEADS out of range");
static_assert(MSDA_CFG_POINTS >= 1, "MSDA_NUM_POINTS out of range");
static_assert(MAX_SAMPLES >= 1, "invalid MSDA sample count");
static_assert(QTILE >= 1, "QTILE underflow: reduce heads/levels/points or raise tile budget");
static_assert(QTILE * MAX_SAMPLES <= MSDA_TARGET_TILE_SAMPLES, "tile samples exceed UB budget");
static_assert(MSDA_CFG_MASK_BYTES >= 32, "mask slot underflow");
static_assert(MSDA_CFG_GATHER_CHUNK >= 1, "invalid gather chunk");
constexpr int32_t TRANS_TILE_S = 128;
constexpr int32_t TILE_SAMPLES = QTILE * MAX_SAMPLES;
constexpr int32_t TILE_CORNERS = TILE_SAMPLES * 4;
constexpr int32_t QUERY_CORNERS = MAX_SAMPLES * 4;
constexpr int32_t GATHER_UNROLL = 16;
constexpr int32_t GATHER_CHUNK = MSDA_CFG_GATHER_CHUNK;
constexpr int32_t CHUNK_CORNERS = GATHER_CHUNK * 4;
constexpr int32_t MASK_SLOT = MSDA_CFG_MASK_BYTES;
constexpr int32_t WEIGHT_EXP_HEAD = MSDA_CFG_WEIGHT_EXP_HEAD;

__aicore__ inline int32_t AlignUp16(int32_t x)
{
    return ((x + 15) / 16) * 16;
}

__aicore__ inline int32_t AlignUp8(int32_t x)
{
    return ((x + 7) / 8) * 8;
}

__aicore__ inline int32_t AlignUp64(int32_t x)
{
    return ((x + 63) / 64) * 64;
}

class KernelMsDeformAttn310B {
public:
    __aicore__ inline void Init(GM_ADDR value, GM_ADDR spatialShapes, GM_ADDR levelStartIndex,
        GM_ADDR samplingLocations, GM_ADDR attentionWeights, GM_ADDR output, GM_ADDR workspace,
        const MsDeformAttn310BTilingData& tiling, TPipe* pipe)
    {
        pipe_ = pipe;
        batch_ = tiling.batch;
        spatialSize_ = tiling.spatialSize;
        numHeads_ = tiling.numHeads;
        channels_ = tiling.channels;
        channelsAlign_ = tiling.channelsAlign;
        numQueries_ = tiling.numQueries;
        numLevels_ = tiling.numLevels;
        numPoints_ = tiling.numPoints;
        queriesPerCore_ = tiling.queriesPerCore;
        locFp16_ = tiling.locFp16;
        attnFp16_ = tiling.attnFp16;
        coreId_ = GetBlockIdx();

        locCount_ = numHeads_ * numLevels_ * numPoints_ * 2;
        attnCount_ = numHeads_ * numLevels_ * numPoints_;
        samplesPerQuery_ = numHeads_ * numLevels_ * numPoints_;
        samplesPerHead_ = numLevels_ * numPoints_;
        locAlign_ = locFp16_ ? AlignUp16(locCount_) : AlignUp8(locCount_);
        attnAlign_ = attnFp16_ ? AlignUp16(attnCount_) : AlignUp8(attnCount_);
        tileLocAlign_ = AlignUp64(QTILE * locCount_);
        tileAttnAlign_ = AlignUp8(QTILE * attnCount_);
        tileSampleAlign_ = AlignUp8(QTILE * samplesPerQuery_);

        valueInGm_.SetGlobalBuffer((__gm__ half*)value);
        valueGm_.SetGlobalBuffer((__gm__ half*)value);
        wsGm_.SetGlobalBuffer((__gm__ half*)workspace);
        shapesGm_.SetGlobalBuffer((__gm__ int32_t*)spatialShapes);
        startGm_.SetGlobalBuffer((__gm__ int32_t*)levelStartIndex);
        locF32Gm_.SetGlobalBuffer((__gm__ float*)samplingLocations);
        locF16Gm_.SetGlobalBuffer((__gm__ half*)samplingLocations);
        attnF32Gm_.SetGlobalBuffer((__gm__ float*)attentionWeights);
        attnF16Gm_.SetGlobalBuffer((__gm__ half*)attentionWeights);
        outputGm_.SetGlobalBuffer((__gm__ half*)output);

        pipe_->InitBuffer(shapeBuf_, MAX_LEVELS * 2 * sizeof(int32_t));
        pipe_->InitBuffer(startBuf_, MAX_LEVELS * sizeof(int32_t));
        pipe_->InitBuffer(locBuf_, QTILE * locAlign_ * (locFp16_ ? sizeof(half) : sizeof(float)));
        pipe_->InitBuffer(attnBuf_, QTILE * attnAlign_ * (attnFp16_ ? sizeof(half) : sizeof(float)));
        pipe_->InitBuffer(locF32Buf_, tileLocAlign_ * sizeof(float));
        pipe_->InitBuffer(attnF32Buf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(xBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(yBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(hImBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(wImBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(hLowBuf_, tileSampleAlign_ * sizeof(int32_t));
        pipe_->InitBuffer(wLowBuf_, tileSampleAlign_ * sizeof(int32_t));
        pipe_->InitBuffer(weightBuf_, TILE_CORNERS * sizeof(float));
        pipe_->InitBuffer(hScaleBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(wScaleBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(baseBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(rowStrideBuf_, tileSampleAlign_ * sizeof(float));
        pipe_->InitBuffer(offBuf_, TILE_CORNERS * sizeof(int32_t));
        pipe_->InitBuffer(offFBuf_, TILE_CORNERS * sizeof(float));
        pipe_->InitBuffer(cornerBuf0_, CHUNK_CORNERS * MAX_C * sizeof(half));
        pipe_->InitBuffer(cornerBuf1_, CHUNK_CORNERS * MAX_C * sizeof(half));
        pipe_->InitBuffer(cornerFBuf_, CHUNK_CORNERS * MAX_C * sizeof(float));
        pipe_->InitBuffer(weightExpBuf_, 4 * WEIGHT_EXP_HEAD * MAX_C * sizeof(float));
        pipe_->InitBuffer(maskBuf_, 8 * MASK_SLOT);
        pipe_->InitBuffer(accBuf_, MAX_C * sizeof(float));
        pipe_->InitBuffer(tmpBuf_, MAX_C * sizeof(float));
        pipe_->InitBuffer(outBuf_, 2 * MAX_HEADS * MAX_C * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        LoadMeta();
        int32_t totalQueries = batch_ * numQueries_;
        int32_t begin = coreId_ * queriesPerCore_;
        int32_t end = begin + queriesPerCore_;
        if (end > totalQueries) {
            end = totalQueries;
        }
        int32_t idx = begin;
        int32_t boundN = -1;
        filledQCount_ = -1;
        metaReady_ = 0;
        outPing_ = 0;
        outPending_ = 0;
        while (idx < end) {
            int32_t n = idx / numQueries_;
            int32_t q = idx - n * numQueries_;
            int32_t qRemainCore = end - idx;
            int32_t qRemainBatch = numQueries_ - q;
            int32_t qCount = QTILE;
            if (qCount > qRemainCore) {
                qCount = qRemainCore;
            }
            if (qCount > qRemainBatch) {
                qCount = qRemainBatch;
            }
            int32_t nextIdx = idx + qCount;
            int32_t nextN = 0;
            int32_t nextQ = 0;
            int32_t nextCount = 0;
            if (nextIdx < end) {
                nextN = nextIdx / numQueries_;
                nextQ = nextIdx - nextN * numQueries_;
                int32_t nextRemainCore = end - nextIdx;
                int32_t nextRemainBatch = numQueries_ - nextQ;
                nextCount = QTILE;
                if (nextCount > nextRemainCore) {
                    nextCount = nextRemainCore;
                }
                if (nextCount > nextRemainBatch) {
                    nextCount = nextRemainBatch;
                }
            }
            if (n != boundN) {
                BindBatch(n);
                boundN = n;
                filledQCount_ = -1;
            }
            ProcessTile(n, q, qCount, nextN, nextQ, nextCount);
            idx += qCount;
        }
    }

private:
    __aicore__ inline void LoadMeta()
    {
        LocalTensor<int32_t> shapes = shapeBuf_.Get<int32_t>();
        LocalTensor<int32_t> starts = startBuf_.Get<int32_t>();
        DataCopy(shapes, shapesGm_, AlignUp8(numLevels_ * 2));
        DataCopy(starts, startGm_, AlignUp8(numLevels_));
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (int32_t l = 0; l < numLevels_; ++l) {
            levelH_[l] = shapes.GetValue(l * 2);
            levelW_[l] = shapes.GetValue(l * 2 + 1);
            levelStart_[l] = starts.GetValue(l);
        }
        LocalTensor<float> hScale = hScaleBuf_.Get<float>();
        LocalTensor<float> wScale = wScaleBuf_.Get<float>();
        int32_t samplesPerHead = samplesPerHead_;
        int32_t numPoints = numPoints_;
        for (int32_t s = 0; s < samplesPerQuery_; ++s) {
            int32_t rem = s - (s / samplesPerHead) * samplesPerHead;
            int32_t level = rem / numPoints;
            hScale.SetValue(s, static_cast<float>(levelH_[level]));
            wScale.SetValue(s, static_cast<float>(levelW_[level]));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    __aicore__ inline void StartCopyTileMeta(int32_t n, int32_t q0, int32_t qCount)
    {
        int32_t locElems = qCount * locCount_;
        int32_t attnElems = qCount * attnCount_;
        int32_t locCopy = locFp16_ ? AlignUp16(locElems) : AlignUp8(locElems);
        int32_t attnCopy = attnFp16_ ? AlignUp16(attnElems) : AlignUp8(attnElems);
        int64_t locOff = (static_cast<int64_t>(n) * numQueries_ + q0) * locCount_;
        int64_t attnOff = (static_cast<int64_t>(n) * numQueries_ + q0) * attnCount_;
        LocalTensor<float> locF = locF32Buf_.Get<float>();
        LocalTensor<float> attnF = attnF32Buf_.Get<float>();
        if (locFp16_) {
            LocalTensor<half> locH = locBuf_.Get<half>();
            DataCopy(locH, locF16Gm_[locOff], locCopy);
        } else {
            DataCopy(locF, locF32Gm_[locOff], locCopy);
        }
        if (attnFp16_) {
            LocalTensor<half> attnH = attnBuf_.Get<half>();
            DataCopy(attnH, attnF16Gm_[attnOff], attnCopy);
        } else {
            DataCopy(attnF, attnF32Gm_[attnOff], attnCopy);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
        prefLocCopy_ = locCopy;
        prefAttnElems_ = attnElems;
    }

    __aicore__ inline void FinishCopyTileMeta()
    {
        LocalTensor<float> locF = locF32Buf_.Get<float>();
        LocalTensor<float> attnF = attnF32Buf_.Get<float>();
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        if (locFp16_) {
            LocalTensor<half> locH = locBuf_.Get<half>();
            Cast(locF, locH, RoundMode::CAST_NONE, prefLocCopy_);
            PipeBarrier<PIPE_V>();
        }
        if (tileLocAlign_ > prefLocCopy_) {
            Duplicate(locF[prefLocCopy_], 0.0f, tileLocAlign_ - prefLocCopy_);
            PipeBarrier<PIPE_V>();
        }
        if (attnFp16_) {
            LocalTensor<half> attnH = attnBuf_.Get<half>();
            Cast(attnF, attnH, RoundMode::CAST_NONE, AlignUp8(prefAttnElems_));
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CopyTileMeta(int32_t n, int32_t q0, int32_t qCount)
    {
        StartCopyTileMeta(n, q0, qCount);
        FinishCopyTileMeta();
    }

    __aicore__ inline void FillScale(int32_t qCount)
    {
        LocalTensor<float> hScale = hScaleBuf_.Get<float>();
        LocalTensor<float> wScale = wScaleBuf_.Get<float>();
        LocalTensor<float> base = baseBuf_.Get<float>();
        LocalTensor<float> rowStride = rowStrideBuf_.Get<float>();
        int32_t copyCount = AlignUp8(samplesPerQuery_);
        for (int32_t iq = 1; iq < qCount; ++iq) {
            DataCopy(hScale[iq * samplesPerQuery_], hScale, copyCount);
            DataCopy(wScale[iq * samplesPerQuery_], wScale, copyCount);
            DataCopy(base[iq * samplesPerQuery_], base, copyCount);
            DataCopy(rowStride[iq * samplesPerQuery_], rowStride, copyCount);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BindBatch(int32_t n)
    {
        pixStride_ = numHeads_ * channels_;
        int32_t batchBase = n * spatialSize_ * pixStride_;
        for (int32_t l = 0; l < numLevels_; ++l) {
            levelBase_[l] = batchBase + levelStart_[l] * pixStride_;
            rowStride_[l] = levelW_[l] * pixStride_;
        }
        LocalTensor<float> base = baseBuf_.Get<float>();
        LocalTensor<float> rowStride = rowStrideBuf_.Get<float>();
        int32_t samplesPerHead = samplesPerHead_;
        int32_t numPoints = numPoints_;
        for (int32_t s = 0; s < samplesPerQuery_; ++s) {
            int32_t head = s / samplesPerHead;
            int32_t rem = s - head * samplesPerHead;
            int32_t level = rem / numPoints;
            base.SetValue(s, static_cast<float>(levelBase_[level] + head * channels_));
            rowStride.SetValue(s, static_cast<float>(rowStride_[level]));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    __aicore__ inline void VectorizeCoords(int32_t qCount)
    {
        LocalTensor<float> locF = locF32Buf_.Get<float>();
        LocalTensor<float> attnF = attnF32Buf_.Get<float>();
        LocalTensor<float> xUb = xBuf_.Get<float>();
        LocalTensor<float> yUb = yBuf_.Get<float>();
        LocalTensor<float> hIm = hImBuf_.Get<float>();
        LocalTensor<float> wIm = wImBuf_.Get<float>();
        LocalTensor<float> hScale = hScaleBuf_.Get<float>();
        LocalTensor<float> wScale = wScaleBuf_.Get<float>();
        LocalTensor<int32_t> hLow = hLowBuf_.Get<int32_t>();
        LocalTensor<int32_t> wLow = wLowBuf_.Get<int32_t>();
        LocalTensor<float> nw = weightBuf_.Get<float>();
        int32_t sampleAlign = AlignUp8(qCount * samplesPerQuery_);
        int32_t locNeed = AlignUp64(qCount * locCount_);
        LocalTensor<float> ne = nw[sampleAlign];
        LocalTensor<float> sw = nw[sampleAlign * 2];
        LocalTensor<float> se = nw[sampleAlign * 3];

        uint32_t mask = 64;
        uint64_t rsvdCnt = 0;
        uint16_t repeatTime = static_cast<uint16_t>(locNeed / 64);
        GatherMask(xUb, locF, 1, true, mask, {1, repeatTime, 8, 8}, rsvdCnt);
        GatherMask(yUb, locF, 2, true, mask, {1, repeatTime, 8, 8}, rsvdCnt);
        PipeBarrier<PIPE_V>();
        Mul(wIm, xUb, wScale, sampleAlign);
        Mul(hIm, yUb, hScale, sampleAlign);
        PipeBarrier<PIPE_V>();
        Adds(wIm, wIm, -0.5f, sampleAlign);
        Adds(hIm, hIm, -0.5f, sampleAlign);
        PipeBarrier<PIPE_V>();
        Cast(hLow, hIm, RoundMode::CAST_FLOOR, sampleAlign);
        Cast(wLow, wIm, RoundMode::CAST_FLOOR, sampleAlign);
        PipeBarrier<PIPE_V>();
        Cast(xUb, hLow, RoundMode::CAST_NONE, sampleAlign);
        Cast(yUb, wLow, RoundMode::CAST_NONE, sampleAlign);
        PipeBarrier<PIPE_V>();
        Sub(hIm, hIm, xUb, sampleAlign);
        Sub(wIm, wIm, yUb, sampleAlign);
        PipeBarrier<PIPE_V>();
        Duplicate(xUb, 1.0f, sampleAlign);
        Duplicate(yUb, 1.0f, sampleAlign);
        PipeBarrier<PIPE_V>();
        Sub(nw, xUb, hIm, sampleAlign);
        Sub(ne, yUb, wIm, sampleAlign);
        PipeBarrier<PIPE_V>();
        Mul(sw, nw, ne, sampleAlign);
        Mul(se, nw, wIm, sampleAlign);
        PipeBarrier<PIPE_V>();
        Mul(nw, hIm, ne, sampleAlign);
        Mul(ne, hIm, wIm, sampleAlign);
        PipeBarrier<PIPE_V>();
        Mul(xUb, sw, attnF, sampleAlign);
        Mul(yUb, se, attnF, sampleAlign);
        Mul(hIm, nw, attnF, sampleAlign);
        Mul(wIm, ne, attnF, sampleAlign);
        PipeBarrier<PIPE_V>();
        Adds(nw, xUb, 0.0f, sampleAlign);
        Adds(ne, yUb, 0.0f, sampleAlign);
        Adds(sw, hIm, 0.0f, sampleAlign);
        Adds(se, wIm, 0.0f, sampleAlign);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MaskInRange(LocalTensor<uint8_t> mask, LocalTensor<uint8_t> tmp, LocalTensor<float> coord,
        LocalTensor<float> scale, int32_t sampleAlign, int32_t maskBytes)
    {
        CompareScalar(tmp, coord, 0.0f, CMPMODE::GE, sampleAlign);
        Compare(mask, coord, scale, CMPMODE::LT, sampleAlign);
        PipeBarrier<PIPE_V>();
        LocalTensor<uint16_t> maskU16 = mask.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> tmpU16 = tmp.ReinterpretCast<uint16_t>();
        And(maskU16, tmpU16, maskU16, maskBytes / 2);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void VectorizeOobWeights(int32_t qCount)
    {
        LocalTensor<float> xUb = xBuf_.Get<float>();
        LocalTensor<float> yUb = yBuf_.Get<float>();
        LocalTensor<float> hIm = hImBuf_.Get<float>();
        LocalTensor<float> wIm = wImBuf_.Get<float>();
        LocalTensor<float> hScale = hScaleBuf_.Get<float>();
        LocalTensor<float> wScale = wScaleBuf_.Get<float>();
        LocalTensor<int32_t> hLow = hLowBuf_.Get<int32_t>();
        LocalTensor<int32_t> wLow = wLowBuf_.Get<int32_t>();
        LocalTensor<float> nw = weightBuf_.Get<float>();
        LocalTensor<uint8_t> masks = maskBuf_.Get<uint8_t>();
        int32_t sampleAlign = AlignUp8(qCount * samplesPerQuery_);
        int32_t maskBytes = ((sampleAlign / 8 + 31) / 32) * 32;
        LocalTensor<float> ne = nw[sampleAlign];
        LocalTensor<float> sw = nw[sampleAlign * 2];
        LocalTensor<float> se = nw[sampleAlign * 3];
        LocalTensor<uint8_t> maskTop = masks;
        LocalTensor<uint8_t> maskBot = masks[MASK_SLOT];
        LocalTensor<uint8_t> maskLeft = masks[MASK_SLOT * 2];
        LocalTensor<uint8_t> maskRight = masks[MASK_SLOT * 3];
        LocalTensor<uint8_t> maskTmp = masks[MASK_SLOT * 4];
        LocalTensor<uint8_t> maskCorner = masks[MASK_SLOT * 5];
        LocalTensor<uint16_t> topU16 = maskTop.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> botU16 = maskBot.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> leftU16 = maskLeft.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> rightU16 = maskRight.ReinterpretCast<uint16_t>();
        LocalTensor<uint16_t> cornerU16 = maskCorner.ReinterpretCast<uint16_t>();

        Cast(xUb, hLow, RoundMode::CAST_NONE, sampleAlign);
        Cast(yUb, wLow, RoundMode::CAST_NONE, sampleAlign);
        PipeBarrier<PIPE_V>();
        Adds(hIm, xUb, 1.0f, sampleAlign);
        Adds(wIm, yUb, 1.0f, sampleAlign);
        PipeBarrier<PIPE_V>();
        MaskInRange(maskTop, maskTmp, xUb, hScale, sampleAlign, maskBytes);
        MaskInRange(maskBot, maskTmp, hIm, hScale, sampleAlign, maskBytes);
        MaskInRange(maskLeft, maskTmp, yUb, wScale, sampleAlign, maskBytes);
        MaskInRange(maskRight, maskTmp, wIm, wScale, sampleAlign, maskBytes);
        And(cornerU16, topU16, leftU16, maskBytes / 2);
        PipeBarrier<PIPE_V>();
        Select(nw, maskCorner, nw, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        And(cornerU16, topU16, rightU16, maskBytes / 2);
        PipeBarrier<PIPE_V>();
        Select(ne, maskCorner, ne, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        And(cornerU16, botU16, leftU16, maskBytes / 2);
        PipeBarrier<PIPE_V>();
        Select(sw, maskCorner, sw, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        And(cornerU16, botU16, rightU16, maskBytes / 2);
        PipeBarrier<PIPE_V>();
        Select(se, maskCorner, se, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeOffsets(int32_t qCount)
    {
        LocalTensor<float> xUb = xBuf_.Get<float>();
        LocalTensor<float> yUb = yBuf_.Get<float>();
        LocalTensor<float> hIm = hImBuf_.Get<float>();
        LocalTensor<float> wIm = wImBuf_.Get<float>();
        LocalTensor<float> base = baseBuf_.Get<float>();
        LocalTensor<float> rowStride = rowStrideBuf_.Get<float>();
        LocalTensor<int32_t> off = offBuf_.Get<int32_t>();
        LocalTensor<float> offF = offFBuf_.Get<float>();
        LocalTensor<uint8_t> masks = maskBuf_.Get<uint8_t>();
        int32_t sampleAlign = AlignUp8(qCount * samplesPerQuery_);
        LocalTensor<float> off0 = offF;
        LocalTensor<float> off1 = offF[sampleAlign];
        LocalTensor<float> off2 = offF[sampleAlign * 2];
        LocalTensor<float> off3 = offF[sampleAlign * 3];
        LocalTensor<uint8_t> maskTop = masks;
        LocalTensor<uint8_t> maskBot = masks[MASK_SLOT];
        LocalTensor<uint8_t> maskLeft = masks[MASK_SLOT * 2];
        LocalTensor<uint8_t> maskRight = masks[MASK_SLOT * 3];

        Select(xUb, maskTop, xUb, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        Select(yUb, maskLeft, yUb, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        Select(hIm, maskBot, hIm, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        Select(wIm, maskRight, wIm, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, sampleAlign);
        PipeBarrier<PIPE_V>();

        Mul(off0, xUb, rowStride, sampleAlign);
        Mul(off2, hIm, rowStride, sampleAlign);
        PipeBarrier<PIPE_V>();
        Adds(off1, off0, 0.0f, sampleAlign);
        Adds(off3, off2, 0.0f, sampleAlign);
        PipeBarrier<PIPE_V>();
        Muls(yUb, yUb, static_cast<float>(pixStride_), sampleAlign);
        Muls(wIm, wIm, static_cast<float>(pixStride_), sampleAlign);
        PipeBarrier<PIPE_V>();
        Add(off0, off0, yUb, sampleAlign);
        Add(off2, off2, yUb, sampleAlign);
        Add(off1, off1, wIm, sampleAlign);
        Add(off3, off3, wIm, sampleAlign);
        PipeBarrier<PIPE_V>();
        Add(off0, off0, base, sampleAlign);
        Add(off1, off1, base, sampleAlign);
        Add(off2, off2, base, sampleAlign);
        Add(off3, off3, base, sampleAlign);
        PipeBarrier<PIPE_V>();
        Cast(off, off0, RoundMode::CAST_RINT, sampleAlign);
        Cast(off[sampleAlign], off1, RoundMode::CAST_RINT, sampleAlign);
        Cast(off[sampleAlign * 2], off2, RoundMode::CAST_RINT, sampleAlign);
        Cast(off[sampleAlign * 3], off3, RoundMode::CAST_RINT, sampleAlign);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline int32_t MakeOffset(int32_t head, int32_t level, int32_t h, int32_t w)
    {
        return levelBase_[level] + h * rowStride_[level] + w * pixStride_ + head * channels_;
    }

    __aicore__ inline void PrepareSample(int32_t hl, int32_t wl, int32_t head, int32_t level, int32_t off[4],
        int32_t& copyMode)
    {
        int32_t H = levelH_[level];
        int32_t W = levelW_[level];
        bool top = (hl >= 0) && (hl < H);
        bool bot = ((hl + 1) >= 0) && ((hl + 1) < H);
        bool left = (wl >= 0) && (wl < W);
        bool right = ((wl + 1) >= 0) && ((wl + 1) < W);
        int32_t hL = left ? wl : 0;
        int32_t hR = right ? (wl + 1) : 0;
        int32_t rowT = top ? hl : 0;
        int32_t rowB = bot ? (hl + 1) : 0;
        off[0] = MakeOffset(head, level, rowT, hL);
        off[1] = MakeOffset(head, level, rowT, hR);
        off[2] = MakeOffset(head, level, rowB, hL);
        off[3] = MakeOffset(head, level, rowB, hR);
        copyMode = 0;
        if (top && bot && left) {
            copyMode |= 1;
        }
        if (top && bot && right) {
            copyMode |= 2;
        }
        copyMode |= (W << 2);
    }

    __aicore__ inline void CopySample(LocalTensor<half> corners, int32_t si, int32_t sampleCount, int32_t channelsAlign,
        int32_t offTL, int32_t offTR, int32_t offBL, int32_t offBR, int32_t pairOk)
    {
        int32_t plane = sampleCount * channelsAlign;
        uint16_t blockLen = static_cast<uint16_t>((channelsAlign * static_cast<int32_t>(sizeof(half))) / 32);
        if (pairOk != 0) {
            uint16_t srcStride = static_cast<uint16_t>(pixStride_ / 16 - blockLen);
            uint16_t dstStride = static_cast<uint16_t>((plane * static_cast<int32_t>(sizeof(half))) / 32 - blockLen);
            DataCopyParams pair{2, blockLen, srcStride, dstStride};
            DataCopy(corners[si * channelsAlign], valueGm_[offTL], pair);
            DataCopy(corners[2 * plane + si * channelsAlign], valueGm_[offBL], pair);
        } else {
            DataCopy(corners[si * channelsAlign], valueGm_[offTL], channelsAlign);
            DataCopy(corners[plane + si * channelsAlign], valueGm_[offTR], channelsAlign);
            DataCopy(corners[2 * plane + si * channelsAlign], valueGm_[offBL], channelsAlign);
            DataCopy(corners[3 * plane + si * channelsAlign], valueGm_[offBR], channelsAlign);
        }
    }

    __aicore__ inline LocalTensor<half> CornerPing(int32_t ping)
    {
        return ping == 0 ? cornerBuf0_.Get<half>() : cornerBuf1_.Get<half>();
    }

    __aicore__ inline void GatherChunk(int32_t ping, int32_t sampleStart, int32_t sampleCount, int32_t sampleAlign)
    {
        LocalTensor<half> corners = CornerPing(ping);
        LocalTensor<int32_t> off = offBuf_.Get<int32_t>();
        __ubuf__ int32_t* offPtr = (__ubuf__ int32_t*)off.GetPhyAddr();
        int32_t channelsAlign = channelsAlign_;
        int32_t pixStride = pixStride_;
        int32_t i = 0;
        for (; i + GATHER_UNROLL <= sampleCount; i += GATHER_UNROLL) {
            int32_t offTL[GATHER_UNROLL];
            int32_t offTR[GATHER_UNROLL];
            int32_t offBL[GATHER_UNROLL];
            int32_t offBR[GATHER_UNROLL];
            int32_t pairOk[GATHER_UNROLL];
            for (int32_t u = 0; u < GATHER_UNROLL; ++u) {
                int32_t si = sampleStart + i + u;
                offTL[u] = offPtr[si];
                offTR[u] = offPtr[sampleAlign + si];
                offBL[u] = offPtr[sampleAlign * 2 + si];
                offBR[u] = offPtr[sampleAlign * 3 + si];
                pairOk[u] = (offTR[u] - offTL[u] == pixStride) ? 1 : 0;
            }
            for (int32_t u = 0; u < GATHER_UNROLL; ++u) {
                CopySample(corners, i + u, sampleCount, channelsAlign, offTL[u], offTR[u], offBL[u], offBR[u],
                    pairOk[u]);
            }
        }
        for (; i < sampleCount; ++i) {
            int32_t si = sampleStart + i;
            int32_t offTL = offPtr[si];
            int32_t offTR = offPtr[sampleAlign + si];
            int32_t offBL = offPtr[sampleAlign * 2 + si];
            int32_t offBR = offPtr[sampleAlign * 3 + si];
            int32_t pairOk = (offTR - offTL == pixStride) ? 1 : 0;
            CopySample(corners, i, sampleCount, channelsAlign, offTL, offTR, offBL, offBR, pairOk);
        }
    }

    __aicore__ inline void BroadcastHeadWeights(LocalTensor<float> wExp, int32_t sampleBase, int32_t sampleAlign,
        int32_t samples)
    {
        LocalTensor<float> weights = weightBuf_.Get<float>();
        uint8_t brcbRepeat = static_cast<uint8_t>(samples / 8);
        BrcbRepeatParams brcbParams{4, 32};
        for (int32_t k = 0; k < 4; ++k) {
            LocalTensor<float> dst = wExp[k * samples * MAX_C];
            LocalTensor<float> src = weights[k * sampleAlign + sampleBase];
            Brcb(dst, src, brcbRepeat, brcbParams);
            Brcb(dst[8], src, brcbRepeat, brcbParams);
            Brcb(dst[16], src, brcbRepeat, brcbParams);
            Brcb(dst[24], src, brcbRepeat, brcbParams);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MulHeadCorners(LocalTensor<float> cornerF, LocalTensor<float> wExp, int32_t samples,
        int32_t channelsAlign)
    {
        BinaryRepeatParams mulParams{1, 1, 1, 16, 16, 4};
        uint8_t repeat = static_cast<uint8_t>(samples);
        uint64_t mask = static_cast<uint64_t>(channelsAlign);
        for (int32_t k = 0; k < 4; ++k) {
            Mul(cornerF[k * channelsAlign], cornerF[k * channelsAlign], wExp[k * samples * channelsAlign], mask, repeat,
                mulParams);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void BroadcastHeadWeightsHalf(LocalTensor<half> wExp, LocalTensor<half> wSrc, int32_t sampleBase,
        int32_t sampleAlign, int32_t samples)
    {
        LocalTensor<half> weights = offFBuf_.Get<half>();
        int32_t vecSamples = (samples / 8) * 8;
        uint8_t brcbRepeat = static_cast<uint8_t>(vecSamples / 8);
        BrcbRepeatParams brcbParams{2, 16};
        for (int32_t k = 0; k < 4; ++k) {
            LocalTensor<half> dst = wExp[k * samples * MAX_C];
            LocalTensor<half> src = weights[k * sampleAlign + sampleBase];
            Brcb(dst, src, brcbRepeat, brcbParams);
            Brcb(dst[16], src, brcbRepeat, brcbParams);
        }
        PipeBarrier<PIPE_V>();
        if (samples > vecSamples) {
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            for (int32_t k = 0; k < 4; ++k) {
                LocalTensor<half> dst = wExp[k * samples * MAX_C];
                LocalTensor<half> src = weights[k * sampleAlign + sampleBase];
                for (int32_t t = vecSamples; t < samples; ++t) {
                    half w = src.GetValue(t);
                    Duplicate(dst[t * MAX_C], w, MAX_C);
                }
            }
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
        }
    }

    __aicore__ inline void MulHeadCornersHalf(LocalTensor<half> corners, LocalTensor<half> wExp, int32_t samples,
        int32_t channelsAlign)
    {
        BinaryRepeatParams mulParams{1, 1, 1, 2, 2, 2};
        uint8_t repeat = static_cast<uint8_t>(samples);
        uint64_t mask = static_cast<uint64_t>(channelsAlign);
        int32_t plane = samples * channelsAlign;
        for (int32_t k = 0; k < 4; ++k) {
            Mul(corners[k * plane], corners[k * plane], wExp[k * plane], mask, repeat, mulParams);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ReduceHeadSamplesHalf(LocalTensor<half> corners, LocalTensor<half> acc, int32_t samples,
        int32_t channelsAlign)
    {
        int32_t plane = samples * channelsAlign;
        Add(corners, corners, corners[plane], plane);
        PipeBarrier<PIPE_V>();
        Add(corners, corners, corners[2 * plane], plane);
        PipeBarrier<PIPE_V>();
        Add(corners, corners, corners[3 * plane], plane);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams addParams{1, 1, 1, 2, 2, 2};
        uint64_t channelMask = static_cast<uint64_t>(channelsAlign);
        Add(corners, corners, corners[8 * channelsAlign], channelMask, 8, addParams);
        PipeBarrier<PIPE_V>();
        Add(corners, corners, corners[4 * channelsAlign], channelMask, 4, addParams);
        PipeBarrier<PIPE_V>();
        Add(corners, corners, corners[2 * channelsAlign], channelMask, 2, addParams);
        PipeBarrier<PIPE_V>();
        Add(acc, corners, corners[channelsAlign], channelsAlign);
        PipeBarrier<PIPE_V>();
        if (samples == 20) {
            Add(acc, acc, corners[16 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, corners[17 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, corners[18 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, corners[19 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ReduceHeadSamples(LocalTensor<float> cornerF, LocalTensor<float> acc, int32_t samples,
        int32_t channelsAlign)
    {
        BinaryRepeatParams addParams{1, 1, 1, 16, 16, 16};
        uint8_t sampleRepeat = static_cast<uint8_t>(samples);
        uint64_t channelMask = static_cast<uint64_t>(channelsAlign);
        Add(cornerF, cornerF, cornerF[channelsAlign], channelMask, sampleRepeat, addParams);
        PipeBarrier<PIPE_V>();
        Add(cornerF, cornerF, cornerF[2 * channelsAlign], channelMask, sampleRepeat, addParams);
        PipeBarrier<PIPE_V>();
        Add(cornerF, cornerF, cornerF[3 * channelsAlign], channelMask, sampleRepeat, addParams);
        PipeBarrier<PIPE_V>();
        if (samples == 16) {
            Add(cornerF, cornerF, cornerF[8 * 4 * channelsAlign], channelMask, 8, addParams);
            PipeBarrier<PIPE_V>();
            Add(cornerF, cornerF, cornerF[4 * 4 * channelsAlign], channelMask, 4, addParams);
            PipeBarrier<PIPE_V>();
            Add(cornerF, cornerF, cornerF[2 * 4 * channelsAlign], channelMask, 2, addParams);
            PipeBarrier<PIPE_V>();
            Add(acc, cornerF, cornerF[4 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
        } else if (samples == 20) {
            Add(cornerF, cornerF, cornerF[8 * 4 * channelsAlign], channelMask, 8, addParams);
            PipeBarrier<PIPE_V>();
            Add(cornerF, cornerF, cornerF[4 * 4 * channelsAlign], channelMask, 4, addParams);
            PipeBarrier<PIPE_V>();
            Add(cornerF, cornerF, cornerF[2 * 4 * channelsAlign], channelMask, 2, addParams);
            PipeBarrier<PIPE_V>();
            Add(acc, cornerF, cornerF[4 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, cornerF[16 * 4 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, cornerF[17 * 4 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, cornerF[18 * 4 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
            Add(acc, acc, cornerF[19 * 4 * channelsAlign], channelsAlign);
            PipeBarrier<PIPE_V>();
        } else {
            Duplicate(acc, 0.0f, channelsAlign);
            PipeBarrier<PIPE_V>();
            for (int32_t t = 0; t < samples; ++t) {
                Add(acc, acc, cornerF[t * 4 * channelsAlign], channelsAlign);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void AccumulateChunk(int32_t ping, int32_t n, int32_t q0, int32_t sampleStart, int32_t sampleCount,
        int32_t sampleAlign)
    {
        LocalTensor<half> corners = CornerPing(ping);
        LocalTensor<float> cornerF = cornerFBuf_.Get<float>();
        LocalTensor<float> wExp = weightExpBuf_.Get<float>();
        LocalTensor<float> weights = weightBuf_.Get<float>();
        LocalTensor<float> acc = accBuf_.Get<float>();
        LocalTensor<float> sample = tmpBuf_.Get<float>();
        LocalTensor<half> outH = OutPing(outPing_);
        int32_t samplesPerQuery = samplesPerQuery_;
        int32_t samplesPerHead = samplesPerHead_;
        int32_t channelsAlign = channelsAlign_;
        int32_t channels = channels_;
        int32_t numHeads = numHeads_;
        int32_t chunkCorners = sampleCount * 4;
        bool vecWeight = ((samplesPerHead == 16) || (samplesPerHead == 20)) && (channelsAlign == 32) &&
            (sampleCount % samplesPerHead == 0);

        if (!vecWeight) {
            SetFlag<HardEvent::V_S>(EVENT_ID1);
            WaitFlag<HardEvent::V_S>(EVENT_ID1);
            Cast(cornerF, corners, RoundMode::CAST_NONE, chunkCorners * channelsAlign);
            PipeBarrier<PIPE_V>();
        }
        int32_t done = 0;
        while (done < sampleCount) {
            int32_t curStart = sampleStart + done;
            int32_t iq = curStart / samplesPerQuery;
            int32_t s0 = curStart - iq * samplesPerQuery;
            int32_t head = s0 / samplesPerHead;
            int32_t headRemain = samplesPerHead - (s0 - head * samplesPerHead);
            int32_t nThis = sampleCount - done;
            if (nThis > headRemain) {
                nThis = headRemain;
            }
            bool halfHead = vecWeight && nThis == samplesPerHead;
            if (halfHead) {
                LocalTensor<half> headCorner = corners;
                LocalTensor<half> wSrc = weightExpBuf_.Get<half>();
                LocalTensor<half> wExpH = wSrc[64];
                BroadcastHeadWeightsHalf(wExpH, wSrc, curStart, sampleAlign, samplesPerHead);
                MulHeadCornersHalf(headCorner, wExpH, samplesPerHead, channelsAlign);
                ReduceHeadSamplesHalf(headCorner, outH[head * channelsAlign], samplesPerHead, channelsAlign);
            } else {
                Duplicate(acc, 0.0f, channelsAlign);
                PipeBarrier<PIPE_V>();
                Cast(cornerF, corners, RoundMode::CAST_NONE, chunkCorners * channelsAlign);
                PipeBarrier<PIPE_V>();
                for (int32_t t = 0; t < nThis; ++t) {
                    int32_t s = curStart + t;
                    float w0 = weights.GetValue(0 * sampleAlign + s);
                    float w1 = weights.GetValue(1 * sampleAlign + s);
                    float w2 = weights.GetValue(2 * sampleAlign + s);
                    float w3 = weights.GetValue(3 * sampleAlign + s);
                    int32_t si = done + t;
                    Muls(sample, cornerF[si * channelsAlign], w0, channelsAlign);
                    Muls(cornerF[(sampleCount + si) * channelsAlign], cornerF[(sampleCount + si) * channelsAlign], w1,
                        channelsAlign);
                    PipeBarrier<PIPE_V>();
                    Add(sample, sample, cornerF[(sampleCount + si) * channelsAlign], channelsAlign);
                    Muls(cornerF[(2 * sampleCount + si) * channelsAlign],
                        cornerF[(2 * sampleCount + si) * channelsAlign], w2, channelsAlign);
                    PipeBarrier<PIPE_V>();
                    Add(sample, sample, cornerF[(2 * sampleCount + si) * channelsAlign], channelsAlign);
                    Muls(cornerF[(3 * sampleCount + si) * channelsAlign],
                        cornerF[(3 * sampleCount + si) * channelsAlign], w3, channelsAlign);
                    PipeBarrier<PIPE_V>();
                    Add(sample, sample, cornerF[(3 * sampleCount + si) * channelsAlign], channelsAlign);
                    PipeBarrier<PIPE_V>();
                    Add(acc, acc, sample, channelsAlign);
                    PipeBarrier<PIPE_V>();
                }
            }
            if (!halfHead) {
                Cast(outH[head * channelsAlign], acc, RoundMode::CAST_RINT, channelsAlign);
                PipeBarrier<PIPE_V>();
            }
            if (head + 1 == numHeads) {
                if (outPending_ != 0) {
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
                    outPending_ = 0;
                }
                SetFlag<HardEvent::V_MTE3>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID3);
                int64_t outOff = (static_cast<int64_t>(n) * numQueries_ + q0 + iq) * numHeads * channels;
                DataCopy(outputGm_[outOff], outH, numHeads * channelsAlign);
                SetFlag<HardEvent::MTE3_V>(EVENT_ID3);
                outPending_ = 1;
                outPing_ ^= 1;
                outH = OutPing(outPing_);
            }
            done += nThis;
        }
    }

    __aicore__ inline void ProcessTile(int32_t n, int32_t q0, int32_t qCount, int32_t nextN, int32_t nextQ,
        int32_t nextCount)
    {
        if (metaReady_ == 0) {
            CopyTileMeta(n, q0, qCount);
        } else {
            FinishCopyTileMeta();
            metaReady_ = 0;
        }
        if (qCount != filledQCount_) {
            FillScale(qCount);
            filledQCount_ = qCount;
        }
        VectorizeCoords(qCount);
        VectorizeOobWeights(qCount);
        ComputeOffsets(qCount);
        {
            LocalTensor<float> weights = weightBuf_.Get<float>();
            LocalTensor<half> weightH = offFBuf_.Get<half>();
            int32_t weightCount = AlignUp16(4 * AlignUp8(qCount * samplesPerQuery_));
            Cast(weightH, weights, RoundMode::CAST_NONE, weightCount);
            PipeBarrier<PIPE_V>();
        }

        int32_t sampleAlign = AlignUp8(qCount * samplesPerQuery_);
        int32_t totalSamples = qCount * samplesPerQuery_;
        int32_t chunk = GATHER_CHUNK;
        if (chunk > samplesPerQuery_) {
            chunk = samplesPerQuery_;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);

        int32_t chunkId = 0;
        for (int32_t sampleStart = 0; sampleStart < totalSamples; sampleStart += chunk, ++chunkId) {
            int32_t sampleCount = chunk;
            if (sampleStart + sampleCount > totalSamples) {
                sampleCount = totalSamples - sampleStart;
            }
            int32_t ping = chunkId & 1;
            if (ping == 0) {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            } else {
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            }
            GatherChunk(ping, sampleStart, sampleCount, sampleAlign);
            if (ping == 0) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
            if (chunkId > 0) {
                int32_t prev = ping ^ 1;
                int32_t prevStart = sampleStart - chunk;
                int32_t prevCount = chunk;
                if (prev == 0) {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                } else {
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
                }
                AccumulateChunk(prev, n, q0, prevStart, prevCount, sampleAlign);
                if (prev == 0) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                } else {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                }
            }
        }
        int32_t last = (chunkId - 1) & 1;
        int32_t lastStart = (chunkId - 1) * chunk;
        int32_t lastCount = totalSamples - lastStart;
        if (last == 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (nextCount > 0) {
            StartCopyTileMeta(nextN, nextQ, nextCount);
            metaReady_ = 1;
        }
        AccumulateChunk(last, n, q0, lastStart, lastCount, sampleAlign);
        if (last == 0) {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        }
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        if (outPending_ != 0) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID3);
            outPending_ = 0;
        }
    }

    __aicore__ inline LocalTensor<half> OutPing(int32_t ping)
    {
        LocalTensor<half> outH = outBuf_.Get<half>();
        return ping == 0 ? outH : outH[MAX_HEADS * MAX_C];
    }

    TPipe* pipe_;
    TBuf<TPosition::VECCALC> shapeBuf_;
    TBuf<TPosition::VECCALC> startBuf_;
    TBuf<TPosition::VECCALC> locBuf_;
    TBuf<TPosition::VECCALC> attnBuf_;
    TBuf<TPosition::VECCALC> locF32Buf_;
    TBuf<TPosition::VECCALC> attnF32Buf_;
    TBuf<TPosition::VECCALC> xBuf_;
    TBuf<TPosition::VECCALC> yBuf_;
    TBuf<TPosition::VECCALC> hImBuf_;
    TBuf<TPosition::VECCALC> wImBuf_;
    TBuf<TPosition::VECCALC> hLowBuf_;
    TBuf<TPosition::VECCALC> wLowBuf_;
    TBuf<TPosition::VECCALC> weightBuf_;
    TBuf<TPosition::VECCALC> hScaleBuf_;
    TBuf<TPosition::VECCALC> wScaleBuf_;
    TBuf<TPosition::VECCALC> baseBuf_;
    TBuf<TPosition::VECCALC> rowStrideBuf_;
    TBuf<TPosition::VECCALC> offBuf_;
    TBuf<TPosition::VECCALC> offFBuf_;
    TBuf<TPosition::VECCALC> cornerBuf0_;
    TBuf<TPosition::VECCALC> cornerBuf1_;
    TBuf<TPosition::VECCALC> cornerFBuf_;
    TBuf<TPosition::VECCALC> weightExpBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> outBuf_;

    GlobalTensor<half> valueInGm_;
    GlobalTensor<half> valueGm_;
    GlobalTensor<half> wsGm_;
    GlobalTensor<int32_t> shapesGm_;
    GlobalTensor<int32_t> startGm_;
    GlobalTensor<float> locF32Gm_;
    GlobalTensor<half> locF16Gm_;
    GlobalTensor<float> attnF32Gm_;
    GlobalTensor<half> attnF16Gm_;
    GlobalTensor<half> outputGm_;

    int32_t batch_ = 0;
    int32_t spatialSize_ = 0;
    int32_t numHeads_ = 0;
    int32_t channels_ = 0;
    int32_t channelsAlign_ = 0;
    int32_t numQueries_ = 0;
    int32_t numLevels_ = 0;
    int32_t numPoints_ = 0;
    int32_t queriesPerCore_ = 0;
    int32_t locFp16_ = 0;
    int32_t attnFp16_ = 0;
    int32_t coreId_ = 0;
    int32_t locCount_ = 0;
    int32_t attnCount_ = 0;
    int32_t locAlign_ = 0;
    int32_t attnAlign_ = 0;
    int32_t samplesPerQuery_ = 0;
    int32_t samplesPerHead_ = 0;
    int32_t tileLocAlign_ = 0;
    int32_t tileAttnAlign_ = 0;
    int32_t tileSampleAlign_ = 0;
    int32_t pixStride_ = 0;
    int32_t filledQCount_ = -1;
    int32_t metaReady_ = 0;
    int32_t prefLocCopy_ = 0;
    int32_t prefAttnElems_ = 0;
    int32_t outPing_ = 0;
    int32_t outPending_ = 0;
    int32_t levelH_[MAX_LEVELS];
    int32_t levelW_[MAX_LEVELS];
    int32_t levelStart_[MAX_LEVELS];
    int32_t levelBase_[MAX_LEVELS];
    int32_t rowStride_[MAX_LEVELS];
    int32_t headBase_[MAX_HEADS];
};

extern "C" __global__ __aicore__ void ms_deform_attn310_b(
    GM_ADDR value, GM_ADDR spatial_shapes, GM_ADDR level_start_index,
    GM_ADDR sampling_locations, GM_ADDR attention_weights, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();
    REGISTER_TILING_DEFAULT(MsDeformAttn310BTilingData);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    KernelMsDeformAttn310B op;
    op.Init(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, output, workspace,
        tilingData, &pipe);
    op.Process();
}
