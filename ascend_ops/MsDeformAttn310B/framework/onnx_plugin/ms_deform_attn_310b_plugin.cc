#include "graph/operator.h"
#include "register/register.h"

using namespace ge;

namespace domi {

Status ParseOnnxParamsMsDeformAttn310B(const ge::Operator& op_src, ge::Operator& op_dest)
{
    (void)op_src;
    (void)op_dest;
    return SUCCESS;
}

REGISTER_CUSTOM_OP("MsDeformAttn310B")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::16::MsDeformAttn310B")})
    .ParseParamsByOperatorFn(ParseOnnxParamsMsDeformAttn310B)
    .ImplyType(ImplyType::TVM);

}  // namespace domi
