import argparse
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def fuse_occhead(in_path: str, out_path: str):
    model = onnx.load(in_path)
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}

    # Locate Transpose_196 and ArgMax_216
    transpose_idx = None
    argmax_idx = None
    for idx, node in enumerate(graph.node):
        if node.name == "Transpose_196" and node.op_type == "Transpose":
            transpose_idx = idx
        if node.name == "ArgMax_216" and node.op_type == "ArgMax":
            argmax_idx = idx

    if transpose_idx is None or argmax_idx is None:
        raise RuntimeError("Could not locate Transpose_196 .. ArgMax_216 in ONNX graph")

    feat_in = graph.node[transpose_idx].input[0]       # '371': [1, 256, 200, 200]
    occ_out = graph.node[argmax_idx].output[0]         # 'cls_occ_label': [1, 200, 200, 16]

    # Extract MLP weights & biases
    w1 = inits["405"].astype(np.float32)                       # (256, 512)
    b1 = inits["occ_head.predicter.0.bias"].astype(np.float32) # (512,)
    w2 = inits["406"].astype(np.float32)                       # (512, 288)
    b2 = inits["occ_head.predicter.2.bias"].astype(np.float32) # (288,)

    assert w1.shape == (256, 512), f"Unexpected W1 shape: {w1.shape}"
    assert b1.shape == (512,), f"Unexpected b1 shape: {b1.shape}"
    assert w2.shape == (512, 288), f"Unexpected W2 shape: {w2.shape}"
    assert b2.shape == (288,), f"Unexpected b2 shape: {b2.shape}"

    # Pre-transpose weights to row-major [N, K] (equivalent to col-major [K, N] for WMMA matrix_b)
    w1_t_fp16 = np.ascontiguousarray(w1.T.astype(np.float16))  # (512, 256)
    b1_fp16 = np.ascontiguousarray(b1.astype(np.float16))      # (512,)

    # Unpadded W2^T (288, 512) row-major: 288 = 4 warps x 72 cols (9x m16n8k16 tiles, 0 padding!)
    w2_t_fp16 = np.ascontiguousarray(w2.T.astype(np.float16))  # (288, 512)
    b2_fp16 = np.ascontiguousarray(b2.astype(np.float16))      # (288,)

    # Add packed FP16 initializers
    new_inits = [
        numpy_helper.from_array(w1_t_fp16, name="fused_occ_w1_t"),
        numpy_helper.from_array(b1_fp16, name="fused_occ_b1"),
        numpy_helper.from_array(w2_t_fp16, name="fused_occ_w2_t"),
        numpy_helper.from_array(b2_fp16, name="fused_occ_b2"),
    ]

    # Remove old OccHead nodes [transpose_idx .. argmax_idx]
    removed_nodes = list(graph.node[transpose_idx : argmax_idx + 1])
    del graph.node[transpose_idx : argmax_idx + 1]

    # Create fused TensorRT plugin node
    fused_node = helper.make_node(
        "TRT_FusedOccHead",
        inputs=[feat_in, "fused_occ_w1_t", "fused_occ_b1", "fused_occ_w2_t", "fused_occ_b2"],
        outputs=[occ_out],
        name="TRT_FusedOccHead_196",
        hidden_dim=512,
        num_z=16,
        num_classes=18,
    )
    graph.node.insert(transpose_idx, fused_node)

    # Prune old unused initializers belonging exclusively to removed nodes
    used_inputs = set()
    for n in graph.node:
        used_inputs.update(n.input)
    kept_inits = [init for init in graph.initializer if init.name in used_inputs]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    graph.initializer.extend(new_inits)

    onnx.save(model, out_path)
    print(f"Fused {len(removed_nodes)} OccHead nodes ({removed_nodes[0].name} .. {removed_nodes[-1].name}) -> TRT_FusedOccHead_196")
    print(f"  Input : {feat_in} [1, 256, 200, 200]")
    print(f"  Output: {occ_out} [1, 200, 200, 16] (INT32)")
    print(f"Saved fused ONNX to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="onnx_for_c_trt/flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx")
    parser.add_argument("--output", default="onnx_for_c_trt/flashocc-r50/bevdet_fp16_fused_occhead.onnx")
    args = parser.parse_args()
    fuse_occhead(args.input, args.output)
