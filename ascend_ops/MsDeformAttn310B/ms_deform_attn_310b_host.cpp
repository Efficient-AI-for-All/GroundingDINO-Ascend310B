#include "ms_deform_attn_310b_tiling.h"
#include "msda_build_config.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    MsDeformAttn310BTilingData* tiling = context->GetTilingData<MsDeformAttn310BTilingData>();
    const gert::Shape& valueShape = context->GetInputShape(0)->GetOriginShape();
    const gert::Shape& locShape = context->GetInputShape(3)->GetOriginShape();
    if (valueShape.GetDimNum() != 4 || locShape.GetDimNum() != 6) {
        return ge::GRAPH_FAILED;
    }

    int32_t batch = static_cast<int32_t>(valueShape.GetDim(0));
    int32_t spatialSize = static_cast<int32_t>(valueShape.GetDim(1));
    int32_t numHeads = static_cast<int32_t>(valueShape.GetDim(2));
    int32_t channels = static_cast<int32_t>(valueShape.GetDim(3));
    int32_t numQueries = static_cast<int32_t>(locShape.GetDim(1));
    int32_t numLevels = static_cast<int32_t>(locShape.GetDim(3));
    int32_t numPoints = static_cast<int32_t>(locShape.GetDim(4));
    int32_t channelsAlign = ((channels + 15) / 16) * 16;
    if (numLevels != MSDA_CFG_LEVELS || numHeads != MSDA_CFG_HEADS || numPoints != MSDA_CFG_POINTS) {
        return ge::GRAPH_FAILED;
    }
    if (numHeads * numLevels * numPoints > MSDA_CFG_SAMPLES || channelsAlign > 32 || numHeads > 16) {
        return ge::GRAPH_FAILED;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t numCores = platform.GetCoreNumAiv();
    if (numCores == 0) {
        numCores = platform.GetCoreNum();
    }
    if (numCores == 0) {
        numCores = 1;
    }
    int32_t totalQueries = batch * numQueries;
    if (static_cast<int32_t>(numCores) > totalQueries) {
        numCores = static_cast<uint32_t>(totalQueries > 0 ? totalQueries : 1);
    }
    int32_t queriesPerCore = (totalQueries + static_cast<int32_t>(numCores) - 1) / static_cast<int32_t>(numCores);

    auto* locDesc = context->GetInputDesc(3);
    auto* attnDesc = context->GetInputDesc(4);
    tiling->batch = batch;
    tiling->spatialSize = spatialSize;
    tiling->numHeads = numHeads;
    tiling->channels = channels;
    tiling->channelsAlign = channelsAlign;
    tiling->numQueries = numQueries;
    tiling->numLevels = numLevels;
    tiling->numPoints = numPoints;
    tiling->numCores = static_cast<int32_t>(numCores);
    tiling->queriesPerCore = queriesPerCore;
    tiling->locFp16 = (locDesc != nullptr && locDesc->GetDataType() == ge::DT_FLOAT16) ? 1 : 0;
    tiling->attnFp16 = (attnDesc != nullptr && attnDesc->GetDataType() == ge::DT_FLOAT16) ? 1 : 0;

    context->SetBlockDim(numCores);
    size_t* ws = context->GetWorkspaceSizes(1);
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* valueShape = context->GetInputShape(0);
    const gert::Shape* locShape = context->GetInputShape(3);
    gert::Shape* outShape = context->GetOutputShape(0);
    int64_t batch = valueShape->GetDim(0);
    int64_t numHeads = valueShape->GetDim(2);
    int64_t channels = valueShape->GetDim(3);
    int64_t numQueries = locShape->GetDim(1);
    outShape->SetDimNum(3);
    outShape->SetDim(0, batch);
    outShape->SetDim(1, numQueries);
    outShape->SetDim(2, numHeads * channels);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class MsDeformAttn310B : public OpDef {
public:
    explicit MsDeformAttn310B(const char* name) : OpDef(name)
    {
        this->Input("value")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("spatial_shapes")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("level_start_index")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("sampling_locations")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Input("attention_weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend310b");
    }
};
OP_ADD(MsDeformAttn310B);
}  // namespace ops
