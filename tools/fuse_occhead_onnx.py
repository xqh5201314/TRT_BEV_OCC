import argparse
from typing import Dict, List, Optional, Tuple
import numpy as np
import onnx
from onnx import helper, numpy_helper


ACT_MAP = {
    "Softplus": 0,
    "Relu": 1,
    "Gelu": 3,
}


def _get_const_value(name: str, inits: Dict[str, np.ndarray], prod: Dict[str, onnx.NodeProto]) -> Optional[np.ndarray]:
    if name in inits:
        return inits[name]
    node = prod.get(name)
    if node is not None and node.op_type == "Constant":
        for attr in node.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
            if attr.name == "value_int":
                return np.array([attr.i], dtype=np.int64)
            if attr.name == "value_ints":
                return np.array(list(attr.ints), dtype=np.int64)
    return None


def _get_mat_and_input(node: onnx.NodeProto, inits: Dict[str, np.ndarray],
                       prod: Dict[str, onnx.NodeProto]) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """Return (activation_tensor_name, weight_ndarray) for MatMul or Add."""
    for idx in (0, 1):
        arr = _get_const_value(node.input[idx], inits, prod)
        if arr is not None:
            return node.input[1 - idx], arr.astype(np.float32)
    return None, None


def _infer_dz_and_classes(reshape_node: onnx.NodeProto,
                          out_dim: int,
                          inits: Dict[str, np.ndarray],
                          prod: Dict[str, onnx.NodeProto],
                          cli_z: Optional[int],
                          cli_c: Optional[int]) -> Tuple[int, int]:
    if cli_z is not None and cli_c is not None:
        return cli_z, cli_c
    shape_name = reshape_node.input[1]
    arr = _get_const_value(shape_name, inits, prod)
    if arr is not None and arr.size >= 2:
        dz, nc = int(arr.reshape(-1)[-2]), int(arr.reshape(-1)[-1])
        if dz > 0 and nc > 0 and dz * nc == out_dim:
            return dz, nc
    # Trace Concat(Unsqueeze(dim0), Unsqueeze(dim1), Unsqueeze(dim2), const(Dz), const(C))
    s_node = prod.get(shape_name)
    if s_node is not None and s_node.op_type == "Concat" and len(s_node.input) >= 2:
        v_z = _get_const_value(s_node.input[-2], inits, prod)
        v_c = _get_const_value(s_node.input[-1], inits, prod)
        if v_z is not None and v_c is not None:
            dz, nc = int(v_z.reshape(-1)[0]), int(v_c.reshape(-1)[0])
            if dz > 0 and nc > 0 and dz * nc == out_dim:
                return dz, nc
    if out_dim == 288:
        return 16, 18
    if out_dim % 16 == 0:
        return 16, out_dim // 16
    raise RuntimeError(f"Could not infer (num_z, num_classes) for out_dim={out_dim}; pass --num-z and --num-classes.")


def _collect_dead_shape_nodes(nodes: List[onnx.NodeProto],
                              removed_set: set,
                              graph_outputs: set) -> set:
    """Iteratively prune orphaned Shape/Gather/Unsqueeze/Concat/Constant helper nodes."""
    changed = True
    while changed:
        changed = False
        used = set(graph_outputs)
        for idx, n in enumerate(nodes):
            if idx not in removed_set:
                used.update(n.input)
        for idx, n in enumerate(nodes):
            if idx in removed_set:
                continue
            if n.op_type in ("Shape", "Gather", "Unsqueeze", "Concat", "Constant", "Cast", "Slice"):
                if all(o not in used for o in n.output):
                    removed_set.add(idx)
                    changed = True
    return removed_set


def fuse_occhead(in_path: str,
                 out_path: str,
                 output_name: Optional[str] = None,
                 num_z_override: Optional[int] = None,
                 num_classes_override: Optional[int] = None):
    model = onnx.load(in_path)
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    prod: Dict[str, onnx.NodeProto] = {}
    node_idx_map: Dict[int, int] = {}
    for idx, n in enumerate(graph.node):
        node_idx_map[id(n)] = idx
        for o in n.output:
            prod[o] = n

    # 1. Locate ArgMax node matching occupancy output
    argmax_node = None
    for n in reversed(graph.node):
        if n.op_type == "ArgMax":
            if output_name is None or output_name in n.output:
                argmax_node = n
                break
    if argmax_node is None:
        raise RuntimeError(f"Could not locate ArgMax node (output_name={output_name}) in {in_path}")

    occ_out = argmax_node.output[0]
    matched_nodes = [argmax_node]

    # 2. Trace backwards: ArgMax <- Reshape <- Add(b2) <- MatMul(W2) <- Act <- Add(b1) <- MatMul(W1) <- Transpose
    reshape_node = prod.get(argmax_node.input[0])
    if reshape_node is None or reshape_node.op_type != "Reshape":
        raise RuntimeError(f"Expected Reshape before ArgMax, got {reshape_node.op_type if reshape_node else None}")
    matched_nodes.append(reshape_node)

    add2_node = prod.get(reshape_node.input[0])
    if add2_node is None or add2_node.op_type != "Add":
        raise RuntimeError(f"Expected Add(b2) before Reshape, got {add2_node.op_type if add2_node else None}")
    matched_nodes.append(add2_node)
    mm2_out, b2 = _get_mat_and_input(add2_node, inits, prod)
    if mm2_out is None or b2 is None:
        raise RuntimeError("Could not extract bias b2 from Add before Reshape")

    mm2_node = prod.get(mm2_out)
    if mm2_node is None or mm2_node.op_type != "MatMul":
        raise RuntimeError(f"Expected MatMul(W2) before Add(b2), got {mm2_node.op_type if mm2_node else None}")
    matched_nodes.append(mm2_node)
    act_out, w2 = _get_mat_and_input(mm2_node, inits, prod)
    if act_out is None or w2 is None:
        raise RuntimeError("Could not extract weight W2 from MatMul")

    act_node = prod.get(act_out)
    if act_node is None:
        raise RuntimeError("Missing activation node between MatMul(W1) and MatMul(W2)")
    if act_node.op_type in ACT_MAP:
        act_code = ACT_MAP[act_node.op_type]
        matched_nodes.append(act_node)
        add1_out = act_node.input[0]
    elif act_node.op_type == "Mul":
        # Detect SiLU pattern: Mul(x, Sigmoid(x))
        sig_node = None
        x_name = None
        for idx in (0, 1):
            cand = prod.get(act_node.input[idx])
            if cand is not None and cand.op_type == "Sigmoid" and cand.input[0] == act_node.input[1 - idx]:
                sig_node = cand
                x_name = act_node.input[1 - idx]
                break
        if sig_node is None:
            raise RuntimeError("Unsupported Mul activation between MatMul(W1) and MatMul(W2)")
        act_code = 2  # SiLU
        matched_nodes.extend([act_node, sig_node])
        add1_out = x_name
    else:
        raise RuntimeError(f"Unsupported OccHead activation op: {act_node.op_type}")

    add1_node = prod.get(add1_out)
    if add1_node is None or add1_node.op_type != "Add":
        raise RuntimeError(f"Expected Add(b1) before activation, got {add1_node.op_type if add1_node else None}")
    matched_nodes.append(add1_node)
    mm1_out, b1 = _get_mat_and_input(add1_node, inits, prod)
    if mm1_out is None or b1 is None:
        raise RuntimeError("Could not extract bias b1")

    mm1_node = prod.get(mm1_out)
    if mm1_node is None or mm1_node.op_type != "MatMul":
        raise RuntimeError(f"Expected MatMul(W1) before Add(b1), got {mm1_node.op_type if mm1_node else None}")
    matched_nodes.append(mm1_node)
    trans_out, w1 = _get_mat_and_input(mm1_node, inits, prod)
    if trans_out is None or w1 is None:
        raise RuntimeError("Could not extract weight W1")

    trans_node = prod.get(trans_out)
    if trans_node is None or trans_node.op_type != "Transpose":
        raise RuntimeError(f"Expected Transpose before MatMul(W1), got {trans_node.op_type if trans_node else None}")
    matched_nodes.append(trans_node)

    perm = None
    for attr in trans_node.attribute:
        if attr.name == "perm":
            perm = list(attr.ints)
    if perm == [0, 3, 2, 1]:
        swap_hw = 1
    elif perm == [0, 2, 3, 1]:
        swap_hw = 0
    else:
        raise RuntimeError(f"Unsupported Transpose perm={perm}; expected [0,3,2,1] or [0,2,3,1]")

    feat_in = trans_node.input[0]
    assert w1.ndim == 2 and w2.ndim == 2, f"Expected 2D MLP weights, got W1={w1.shape}, W2={w2.shape}"
    in_dim, hidden_dim = w1.shape
    hidden_dim2, out_dim = w2.shape
    assert hidden_dim == hidden_dim2, f"Hidden dim mismatch: W1={w1.shape}, W2={w2.shape}"
    assert b1.reshape(-1).shape[0] == hidden_dim, f"b1 shape {b1.shape} != {hidden_dim}"
    assert b2.reshape(-1).shape[0] == out_dim, f"b2 shape {b2.shape} != {out_dim}"

    num_z, num_classes = _infer_dz_and_classes(
        reshape_node, out_dim, inits, prod, num_z_override, num_classes_override
    )

    # Pre-transpose weights to row-major [N, K] FP16 (0 padding!)
    w1_t_fp16 = np.ascontiguousarray(w1.T.astype(np.float16))          # (hidden_dim, in_dim)
    b1_fp16   = np.ascontiguousarray(b1.reshape(-1).astype(np.float16)) # (hidden_dim,)
    w2_t_fp16 = np.ascontiguousarray(w2.T.astype(np.float16))          # (out_dim, hidden_dim)
    b2_fp16   = np.ascontiguousarray(b2.reshape(-1).astype(np.float16)) # (out_dim,)

    new_inits = [
        numpy_helper.from_array(w1_t_fp16, name="fused_occ_w1_t"),
        numpy_helper.from_array(b1_fp16, name="fused_occ_b1"),
        numpy_helper.from_array(w2_t_fp16, name="fused_occ_w2_t"),
        numpy_helper.from_array(b2_fp16, name="fused_occ_b2"),
    ]

    # Mark matched nodes + any dead shape-calculation helper nodes for removal
    removed_indices = {node_idx_map[id(n)] for n in matched_nodes}
    insert_pos = min(removed_indices)
    graph_out_names = {o.name for o in graph.output}
    removed_indices = _collect_dead_shape_nodes(list(graph.node), removed_indices, graph_out_names)

    fused_node = helper.make_node(
        "TRT_FusedOccHead",
        inputs=[feat_in, "fused_occ_w1_t", "fused_occ_b1", "fused_occ_w2_t", "fused_occ_b2"],
        outputs=[occ_out],
        name="TRT_FusedOccHead_0",
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_z=num_z,
        num_classes=num_classes,
        activation=act_code,
        swap_hw=swap_hw,
    )

    new_nodes = []
    inserted = False
    for idx, n in enumerate(graph.node):
        if idx == insert_pos and not inserted:
            new_nodes.append(fused_node)
            inserted = True
        if idx not in removed_indices:
            new_nodes.append(n)
    if not inserted:
        new_nodes.append(fused_node)

    del graph.node[:]
    graph.node.extend(new_nodes)

    # Prune now-unused initializers
    used_inputs = set()
    for n in graph.node:
        used_inputs.update(n.input)
    kept_inits = [init for init in graph.initializer if init.name in used_inputs]
    del graph.initializer[:]
    graph.initializer.extend(kept_inits)
    graph.initializer.extend(new_inits)

    # TensorRT 10+ strictly checks graph output dtype against plugin getOutputDataType() (INT32)
    for out in graph.output:
        if out.name == occ_out and out.type.HasField("tensor_type"):
            out.type.tensor_type.elem_type = onnx.TensorProto.INT32

    onnx.save(model, out_path)
    act_names = {0: "Softplus", 1: "ReLU", 2: "SiLU", 3: "GELU"}
    print(f"Fused {len(removed_indices)} OccHead nodes -> TRT_FusedOccHead_0")
    print(f"  Input : {feat_in} (in_dim={in_dim}, perm={perm}, swap_hw={swap_hw})")
    print(f"  MLP   : {in_dim} -> {hidden_dim} ({act_names[act_code]}) -> {out_dim} ({num_z}x{num_classes})")
    print(f"  Output: {occ_out} (INT32)")
    print(f"Saved fused ONNX to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Auto-detect and fuse FlashOCC OccHead MLP+ArgMax into TRT_FusedOccHead")
    parser.add_argument("--input", default="onnx_for_c_trt/flashocc-r50/bevdet_fp16_fuse_for_c_and_trt.onnx")
    parser.add_argument("--output", default="onnx_for_c_trt/flashocc-r50/bevdet_fp16_fused_occhead.onnx")
    parser.add_argument("--output-name", default=None, help="Target ArgMax output tensor name (default: last ArgMax)")
    parser.add_argument("--num-z", type=int, default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    args = parser.parse_args()
    fuse_occhead(args.input, args.output, args.output_name, args.num_z, args.num_classes)
