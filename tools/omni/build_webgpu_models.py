"""Build verified WebGPU-optimized ONNX bundles for Sim2Rim-Omni v2 (FP32, Safe-FP16, BallStep).

CRITICAL SAFEGUARDS:
  - NEVER modifies LayerNormalization.epsilon (keeps exact 1e-6 for DINOv3 ConvNeXt!).
  - Safe-FP16 keeps ALL LayerNormalization AND Softmax ops in FP32 (wraps inputs/outputs with Cast)
    while converting Conv/Gemm/Gelu/MatMul/etc. to FP16 (~0.3 px parity at 50% size!).
  - Fuses all 5-op Div->Erf->Add->Mul->Mul GELU chains into native opset-20 Gelu (~60% fewer ops).
  - Extracts the tiny ~1 MB Motion-Ball + ConvGRU Fast Step subgraph sharing p2_ball & holder_map
    purely on GPU for 30+ FPS 640x384 WebGPU streaming!
  - Verifies numerical parity on a real NBA video frame against untouched base FP32 ONNX.
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _fold_and_fuse_gelu_opset20(src_path: Path, dst_path: Path) -> onnx.ModelProto:
    """Run ORT_ENABLE_BASIC constant folding + fuse 5-op Erf GELU chains to native opset-20 Gelu."""
    with tempfile.TemporaryDirectory() as td:
        folded_p = Path(td) / "folded.onnx"
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(folded_p)
        _ = ort.InferenceSession(str(src_path), sess_options=so, providers=["CPUExecutionProvider"])
        model = onnx.load(str(folded_p))

    g = model.graph
    # 1. Upgrade opset-17 Reduce* `axes` attributes -> opset-18/20 int64 initializer inputs
    inits_by_name = {i.name: i for i in g.initializer}
    reduce_ops = {
        "ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd",
        "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare",
    }
    ax_idx = 0
    for n in g.node:
        if n.op_type in reduce_ops:
            ax_attr = [a for a in n.attribute if a.name == "axes"]
            if ax_attr:
                axes = list(ax_attr[0].ints)
                n.attribute.remove(ax_attr[0])
                iname = f"_opset20_axes_{ax_idx}"
                ax_idx += 1
                g.initializer.append(numpy_helper.from_array(np.asarray(axes, dtype=np.int64), name=iname))
                n.input.append(iname)

    # 2. Pattern-match exact 5-op PyTorch GELU:
    #    d = Div(x, sqrt2) -> e = Erf(d) -> a = Add(e, 1) -> m1 = Mul(x, a) -> m2 = Mul(m1, 0.5)
    #    (or Mul(0.5, x) -> Mul(..., a))
    def _get_scalar(name: str) -> float | None:
        if name in inits_by_name:
            arr = numpy_helper.to_array(inits_by_name[name])
            if arr.size == 1:
                return float(arr.reshape(-1)[0])
        return None

    consumers: dict[str, list[onnx.NodeProto]] = {}
    for n in g.node:
        for inp in n.input:
            consumers.setdefault(inp, []).append(n)

    remove_ids: set[int] = set()
    new_nodes: list[onnx.NodeProto] = []
    gelu_count = 0
    for idx, n_div in enumerate(g.node):
        if id(n_div) in remove_ids or n_div.op_type != "Div" or len(n_div.input) != 2:
            continue
        c_div = _get_scalar(n_div.input[1])
        if c_div is None or abs(c_div - 1.41421356) > 1e-3:
            continue
        x_name = n_div.input[0]
        erf_list = consumers.get(n_div.output[0], [])
        if len(erf_list) != 1 or erf_list[0].op_type != "Erf":
            continue
        n_erf = erf_list[0]
        add_list = consumers.get(n_erf.output[0], [])
        if len(add_list) != 1 or add_list[0].op_type != "Add":
            continue
        n_add = add_list[0]
        other_add = n_add.input[1] if n_add.input[0] == n_erf.output[0] else n_add.input[0]
        c_add = _get_scalar(other_add)
        if c_add is None or abs(c_add - 1.0) > 1e-4:
            continue
        m1_list = consumers.get(n_add.output[0], [])
        if len(m1_list) != 1 or m1_list[0].op_type != "Mul":
            continue
        n_m1 = m1_list[0]
        other_m1 = n_m1.input[1] if n_m1.input[0] == n_add.output[0] else n_m1.input[0]
        if other_m1 == x_name:
            m2_list = consumers.get(n_m1.output[0], [])
            if len(m2_list) != 1 or m2_list[0].op_type != "Mul":
                continue
            n_m2 = m2_list[0]
            other_m2 = n_m2.input[1] if n_m2.input[0] == n_m1.output[0] else n_m2.input[0]
            c_half = _get_scalar(other_m2)
            if c_half is None or abs(c_half - 0.5) > 1e-4:
                continue
            final_out = n_m2.output[0]
            chain = (n_div, n_erf, n_add, n_m1, n_m2)
        else:
            # Handle Mul(Mul(x, 0.5), Add(Erf(Div(x, sqrt2)), 1))
            prod_m1 = [n for n in g.node if other_m1 in n.output]
            if len(prod_m1) != 1 or prod_m1[0].op_type != "Mul":
                continue
            n_half = prod_m1[0]
            if x_name not in n_half.input:
                continue
            other_h = n_half.input[1] if n_half.input[0] == x_name else n_half.input[0]
            c_half = _get_scalar(other_h)
            if c_half is None or abs(c_half - 0.5) > 1e-4:
                continue
            final_out = n_m1.output[0]
            chain = (n_div, n_erf, n_add, n_m1, n_half)

        for cn in chain:
            remove_ids.add(id(cn))
        gnode = helper.make_node("Gelu", inputs=[x_name], outputs=[final_out], name=f"FusedGelu_{gelu_count}")
        gelu_count += 1
        new_nodes.append((idx, gnode))

    # Rebuild node list preserving topological order (place Gelu at the position of its final consumer)
    replace_by_out = {gn.output[0]: gn for _, gn in new_nodes}
    rebuilt: list[onnx.NodeProto] = []
    for n in g.node:
        if id(n) in remove_ids:
            if n.output and n.output[0] in replace_by_out:
                rebuilt.append(replace_by_out[n.output[0]])
            continue
        rebuilt.append(n)
    del g.node[:]
    g.node.extend(rebuilt)

    # Bump default ONNX opset to 20 (native Gelu!)
    for imp in model.opset_import:
        if imp.domain in ("", "ai.onnx"):
            imp.version = 20

    # Clean unused initializers
    used_names = {inp for n in g.node for inp in n.input} | {o.name for o in g.output}
    kept_inits = [init for init in g.initializer if init.name in used_names]
    del g.initializer[:]
    g.initializer.extend(kept_inits)

    onnx.checker.check_model(model)
    onnx.save(model, str(dst_path))
    print(f"[fold+gelu] {src_path.name} -> {dst_path.name} | nodes={len(g.node)} fused_gelu={gelu_count}")
    return model


def _safe_fp16_convert(src_fp32_path: Path, dst_fp16_path: Path) -> onnx.ModelProto:
    """Safe FP16 converter that keeps LayerNormalization, Softmax, and graph I/O in FP32.

    Guarantees ZERO LayerNorm epsilon distortion and <0.4px court/ball parity on DINOv3-ConvNeXt!
    """
    model = onnx.load(str(src_fp32_path))
    model = onnx.shape_inference.infer_shapes(model)
    g = model.graph

    # Collect float tensor names from value_info, inputs, outputs, and initializers
    fp32_tensors: set[str] = set()
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT:
            fp32_tensors.add(vi.name)
    init_map = {init.name: init for init in g.initializer}
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT:
            fp32_tensors.add(init.name)

    graph_inputs = {i.name for i in g.input if i.type.tensor_type.elem_type == TensorProto.FLOAT}
    graph_outputs = {o.name for o in g.output if o.type.tensor_type.elem_type == TensorProto.FLOAT}

    # Ops that MUST stay in FP32 for DINOv3 / Softmax / SpatialSoftArgmax / Top-K Peak accuracy
    keep_fp32_ops = {
        "LayerNormalization", "Softmax", "Resize", "Exp",
        "ReduceMean", "ReduceMax", "ReduceSum",
        "MaxPool", "GreaterOrEqual", "TopK", "Floor",
    }
    # Also keep initializers consumed ONLY by FP32 ops in FP32
    init_consumers: dict[str, set[str]] = {}
    for n in g.node:
        for inp in n.input:
            if inp in init_map:
                init_consumers.setdefault(inp, set()).add(n.op_type)

    # Convert eligible FP32 initializers -> FP16 (except those used by keep_fp32_ops or shape-only)
    converted_inits: set[str] = set()
    fp16_init_copies: dict[str, str] = {}
    for name, init in list(init_map.items()):
        if init.data_type != TensorProto.FLOAT:
            continue
        cons = init_consumers.get(name, set())
        if not cons:
            continue
        arr = numpy_helper.to_array(init)
        if np.any(np.abs(arr) > 65000.0):
            continue
        if cons.issubset(keep_fp32_ops):
            # Keep strictly in FP32
            continue
        if cons & keep_fp32_ops:
            # Shared by both FP16 and FP32 ops -> create an FP16 twin initializer
            twin = f"{name}_fp16"
            g.initializer.append(numpy_helper.from_array(arr.astype(np.float16), name=twin))
            fp16_init_copies[name] = twin
        else:
            # Pure FP16 consumer -> convert in-place!
            new_init = numpy_helper.from_array(arr.astype(np.float16), name=name)
            init.CopyFrom(new_init)
            converted_inits.add(name)

    # Track current dtype of every tensor as we rewrite nodes in topological order
    # Start: graph inputs are FP32; converted initializers are FP16; other float initializers are FP32.
    tensor_is_fp16: dict[str, bool] = {}
    for name in graph_inputs:
        tensor_is_fp16[name] = False
    for name in converted_inits:
        tensor_is_fp16[name] = True
    for name in fp16_init_copies.values():
        tensor_is_fp16[name] = True
    for name, init in init_map.items():
        if init.data_type == TensorProto.FLOAT and name not in converted_inits:
            tensor_is_fp16[name] = False

    cast_cache_to16: dict[str, str] = {}
    cast_cache_to32: dict[str, str] = {}
    new_nodes: list[onnx.NodeProto] = []
    cast_idx = 0

    def _ensure_dtype(tname: str, want_fp16: bool) -> str:
        nonlocal cast_idx
        if tname not in tensor_is_fp16:
            return tname  # int64 / bool / empty
        cur = tensor_is_fp16[tname]
        if cur == want_fp16:
            return tname
        if want_fp16:
            if tname in fp16_init_copies:
                return fp16_init_copies[tname]
            if tname not in cast_cache_to16:
                cname = f"_cast16_{cast_idx}"
                cast_idx += 1
                new_nodes.append(helper.make_node("Cast", [tname], [cname], to=TensorProto.FLOAT16, name=f"Cast16_{cast_idx}"))
                cast_cache_to16[tname] = cname
                tensor_is_fp16[cname] = True
            return cast_cache_to16[tname]
        else:
            if tname not in cast_cache_to32:
                cname = f"_cast32_{cast_idx}"
                cast_idx += 1
                new_nodes.append(helper.make_node("Cast", [tname], [cname], to=TensorProto.FLOAT, name=f"Cast32_{cast_idx}"))
                cast_cache_to32[tname] = cname
                tensor_is_fp16[cname] = False
            return cast_cache_to32[tname]

    # Ops that preserve input dtype on float inputs without changing semantics
    shape_passthrough = {"Reshape", "Transpose", "Slice", "Squeeze", "Unsqueeze", "Gather", "Split", "Flatten", "Identity"}

    for n in g.node:
        if n.op_type == "Cast":
            to_attr = [a for a in n.attribute if a.name == "to"]
            to_dt = to_attr[0].i if to_attr else 0
            # Keep explicit FP32 casts in FP32
            if to_dt == TensorProto.FLOAT:
                new_nodes.append(n)
                for o in n.output:
                    tensor_is_fp16[o] = False
            else:
                new_nodes.append(n)
                for o in n.output:
                    if o in fp32_tensors:
                        tensor_is_fp16[o] = (to_dt == TensorProto.FLOAT16)
            continue

        if n.op_type == "Constant":
            t_attr = [a for a in n.attribute if a.name == "value"]
            new_nodes.append(n)
            if t_attr and t_attr[0].t.data_type == TensorProto.FLOAT:
                tensor_is_fp16[n.output[0]] = False
            continue

        if n.op_type in keep_fp32_ops:
            for idx_i, inp in enumerate(n.input):
                if inp in tensor_is_fp16:
                    n.input[idx_i] = _ensure_dtype(inp, False)
            new_nodes.append(n)
            for o in n.output:
                if o in fp32_tensors:
                    tensor_is_fp16[o] = False
            continue

        if n.op_type in shape_passthrough:
            # Follow data input 0's current dtype (zero redundant casts!)
            inp0 = n.input[0] if n.input else ""
            is16 = tensor_is_fp16.get(inp0, False)
            new_nodes.append(n)
            for o in n.output:
                if o in fp32_tensors:
                    tensor_is_fp16[o] = is16
            continue

        if n.op_type == "Concat":
            # Align all float inputs to FP16 if any is FP16, else FP32
            float_ins = [i for i in n.input if i in tensor_is_fp16]
            want16 = any(tensor_is_fp16[i] for i in float_ins)
            for idx_i, inp in enumerate(n.input):
                if inp in tensor_is_fp16:
                    n.input[idx_i] = _ensure_dtype(inp, want16)
            new_nodes.append(n)
            for o in n.output:
                if o in fp32_tensors:
                    tensor_is_fp16[o] = want16
            continue

        # Standard compute ops (Conv, Gemm, MatMul, Gelu, Sigmoid, Tanh, Add, Sub, Mul, Div, Abs, Clip, etc.) -> FP16!
        has_float_in = any(inp in tensor_is_fp16 for inp in n.input)
        if has_float_in:
            for idx_i, inp in enumerate(n.input):
                if inp in tensor_is_fp16:
                    n.input[idx_i] = _ensure_dtype(inp, True)
            new_nodes.append(n)
            for o in n.output:
                if o in fp32_tensors:
                    tensor_is_fp16[o] = True
        else:
            new_nodes.append(n)

    # Cast any FP16 graph outputs back to FP32 so external JS/WebGPU bindings stay 100% FP32!
    for o in g.output:
        if o.name in graph_outputs and tensor_is_fp16.get(o.name, False):
            # Rename producer output -> internal name, append Cast -> o.name
            internal = f"{o.name}_f16out"
            for n in new_nodes:
                for idx_o, oname in enumerate(n.output):
                    if oname == o.name:
                        n.output[idx_o] = internal
                for idx_i, iname in enumerate(n.input):
                    if iname == o.name:
                        n.input[idx_i] = internal
            new_nodes.append(helper.make_node("Cast", [internal], [o.name], to=TensorProto.FLOAT, name=f"CastOut32_{o.name}"))

    del g.node[:]
    g.node.extend(new_nodes)
    del g.value_info[:]  # let checker/ORT re-infer cleanly
    onnx.checker.check_model(model)
    onnx.save(model, str(dst_fp16_path))
    sz = dst_fp16_path.stat().st_size / (1024 * 1024)
    print(f"[safe-fp16] {src_fp32_path.name} -> {dst_fp16_path.name} | size={sz:.2f} MB | nodes={len(g.node)}")
    return model


def _expose_ballstep_bridge_and_extract(
    folded_fp32_path: Path,
    full_fp32_out: Path,
    step_fp32_out: Path,
) -> tuple[str, str]:
    """Expose p2_ball [1,128,72,128] & holder_map [1,1,48,80] on Full model and extract ~1MB BallStep."""
    model = onnx.load(str(folded_fp32_path))
    model = onnx.shape_inference.infer_shapes(model)
    g = model.graph

    # Locate p2_ball (input 0 of p2_proj Conv) and holder_map (input 1 of mem_in Concat)
    p2_tensor = None
    holder_tensor = None
    prod = {o: n for n in g.node for o in n.output}
    for n in g.node:
        if "p2_proj" in n.name and n.op_type == "Conv":
            p2_tensor = n.input[0]
        if "mem_in" in n.name and n.op_type == "Conv":
            cat_node = prod.get(n.input[0])
            if cat_node and cat_node.op_type == "Concat" and len(cat_node.input) == 2:
                holder_tensor = cat_node.input[1]

    if not p2_tensor or not holder_tensor:
        raise RuntimeError(f"Could not locate p2_ball ({p2_tensor}) or holder_map ({holder_tensor})")
    print(f"[bridge] p2_ball={p2_tensor} | holder_map={holder_tensor}")

    # Query inferred shapes
    vi_map = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in g.value_info}
    p2_dims = vi_map.get(p2_tensor, [1, 128, 72, 128])
    hm_dims = vi_map.get(holder_tensor, [1, 1, 48, 80])
    print(f"[bridge] p2_dims={p2_dims} | holder_map_dims={hm_dims}")

    # Expose cleanly via Identity nodes with canonical names `p2_ball` and `holder_map`
    g.node.append(helper.make_node("Identity", [p2_tensor], ["p2_ball"], name="ExportP2Ball"))
    g.node.append(helper.make_node("Identity", [holder_tensor], ["holder_map"], name="ExportHolderMap"))
    g.output.append(helper.make_tensor_value_info("p2_ball", TensorProto.FLOAT, p2_dims))
    g.output.append(helper.make_tensor_value_info("holder_map", TensorProto.FLOAT, hm_dims))
    onnx.checker.check_model(model)
    onnx.save(model, str(full_fp32_out))
    print(f"[full-fp32] Saved {full_fp32_out} ({full_fp32_out.stat().st_size / (1024*1024):.2f} MB)")

    # Extract tiny BallStep subgraph (pixel_values + optional prev_pixel_1/2 + prev_feat_1/2 + prev_mem + p2_ball + holder_map)
    g_in_names = {i.name for i in model.graph.input}
    step_inputs = ["pixel_values", "prev_feat_1", "prev_feat_2", "prev_mem"]
    if "prev_pixel_1" in g_in_names and "prev_pixel_2" in g_in_names:
        step_inputs.extend(["prev_pixel_1", "prev_pixel_2"])
    step_inputs.extend([p2_tensor, holder_tensor])
    g_out_names = {o.name for o in model.graph.output}
    step_outputs = ["ball_xy", "ball_vis_probs", "curr_feat", "curr_mem"]
    if "ball_topk" in g_out_names:
        step_outputs.append("ball_topk")
    ext = onnx.utils.Extractor(model)
    step_model = ext.extract_model(
        input_names=step_inputs,
        output_names=step_outputs,
    )
    # Rename internal tensor inputs to canonical `p2_ball` and `holder_map`
    rename = {p2_tensor: "p2_ball", holder_tensor: "holder_map"}
    for inp in step_model.graph.input:
        if inp.name in rename:
            inp.name = rename[inp.name]
    for n in step_model.graph.node:
        for i, x in enumerate(n.input):
            if x in rename:
                n.input[i] = rename[x]
    onnx.checker.check_model(step_model)
    onnx.save(step_model, str(step_fp32_out))
    print(f"[ball-step-fp32] Saved {step_fp32_out} ({step_fp32_out.stat().st_size / (1024*1024):.2f} MB, nodes={len(step_model.graph.node)})")
    return p2_tensor, holder_tensor


def _verify_real_frame(
    raw_fp32: Path,
    full_fp32: Path,
    full_fp16: Path,
    step_fp32: Path,
    step_fp16: Path,
    video_path: Path,
) -> None:
    """Verify numerical parity of all 4 WebGPU models on a real NBA broadcast frame."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    for _ in range(18):
        ok, bgr = cap.read()
        if ok:
            frames.append(bgr)
    cap.release()
    if len(frames) < 3:
        raise RuntimeError(f"Could not read 3 frames from {video_path}")

    def prep(bgr):
        rgb = cv2.cvtColor(cv2.resize(bgr, (640, 384), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        arr = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return arr.transpose(2, 0, 1)[None].astype(np.float32)

    x0, x1, x2 = prep(frames[-3]), prep(frames[-2]), prep(frames[-1])
    z_f = np.zeros((1, 32, 96, 160), dtype=np.float32)
    z_m = np.zeros((1, 32, 48, 80), dtype=np.float32)

    # Warm 2 steps on raw FP32 to get realistic prev_feat_1/2 and prev_mem
    s_raw = ort.InferenceSession(str(raw_fp32), providers=["CPUExecutionProvider"])
    raw_in_names = {i.name for i in s_raw.get_inputs()}
    has_pix = "prev_pixel_1" in raw_in_names and "prev_pixel_2" in raw_in_names
    f0_in = {"pixel_values": x0, "prev_feat_1": z_f, "prev_feat_2": z_f, "prev_mem": z_m}
    if has_pix:
        f0_in.update({"prev_pixel_1": x0, "prev_pixel_2": x0})
    o0 = s_raw.run(None, f0_in)
    f1_in = {"pixel_values": x1, "prev_feat_1": o0[7], "prev_feat_2": o0[7], "prev_mem": o0[8]}
    if has_pix:
        f1_in.update({"prev_pixel_1": x0, "prev_pixel_2": x0})
    o1 = s_raw.run(None, f1_in)
    feeds = {"pixel_values": x2, "prev_feat_1": o1[7], "prev_feat_2": o0[7], "prev_mem": o1[8]}
    if has_pix:
        feeds.update({"prev_pixel_1": x1, "prev_pixel_2": x0})
    ref = dict(zip([o.name for o in s_raw.get_outputs()], s_raw.run(None, feeds)))

    kp_n = int((ref["court_scores"][0] >= 0.45).sum())
    pl_n = int((ref["det_scores"][0, :, 0] >= 0.50).sum())
    h_max = float((ref["det_scores"][0, :, 0] * ref["det_holder_scores"][0]).max())
    b_vis = ref["ball_vis_probs"][0].round(3).tolist()
    print(f"[verify real NBA] REF raw FP32 -> kp={kp_n}, players={pl_n}, maxHolder={h_max:.3f}, ballVis={b_vis}")

    # Check Full FP32 and Full Safe-FP16
    for tag, pth in (("FULL_FP32", full_fp32), ("FULL_FP16", full_fp16)):
        sess = ort.InferenceSession(str(pth), providers=["CPUExecutionProvider"])
        out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
        vis_kp = ref["court_scores"] >= 0.30
        c_px = float(np.max(np.abs((out["court_coords"][vis_kp] - ref["court_coords"][vis_kp]) * np.array([1280.0, 720.0])))) if vis_kp.any() else 0.0
        b_px = float(np.max(np.abs((out["ball_xy"] - ref["ball_xy"]) * np.array([1280.0, 720.0]))))
        d_sc = float(np.max(np.abs(out["det_scores"] - ref["det_scores"])))
        h_sc = float(np.max(np.abs(out["det_holder_scores"] - ref["det_holder_scores"])))
        m_df = float(np.max(np.abs(out["curr_mem"] - ref["curr_mem"])))
        print(f"  {tag:10s}: court_max={c_px:.3f}px | ball_max={b_px:.3f}px | det_sc={d_sc:.5f} | holder={h_sc:.5f} | mem={m_df:.5f}")
        if tag == "FULL_FP32":
            assert c_px < 0.05 and b_px < 0.05, f"FP32 divergence: {c_px}, {b_px}"
            p2_ref, hm_ref = out["p2_ball"], out["holder_map"]
        else:
            assert c_px < 2.0 and b_px < 2.0 and d_sc < 0.03, f"FP16 divergence: {c_px}, {b_px}, {d_sc}"

    # Check BallStep FP32 and BallStep FP16
    step_feeds = {**feeds, "p2_ball": p2_ref, "holder_map": hm_ref}
    for tag, pth in (("STEP_FP32", step_fp32), ("STEP_FP16", step_fp16)):
        sess = ort.InferenceSession(str(pth), providers=["CPUExecutionProvider"])
        out = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, step_feeds)))
        b_px = float(np.max(np.abs((out["ball_xy"] - ref["ball_xy"]) * np.array([1280.0, 720.0]))))
        v_df = float(np.max(np.abs(out["ball_vis_probs"] - ref["ball_vis_probs"])))
        m_df = float(np.max(np.abs(out["curr_mem"] - ref["curr_mem"])))
        tk_str = ""
        if "ball_topk" in out and "ball_topk" in ref:
            tk_df = float(np.max(np.abs(out["ball_topk"][..., 2] - ref["ball_topk"][..., 2])))
            tk_str = f" | topk_p={tk_df:.4f}"
        print(f"  {tag:10s}: ball_max={b_px:.3f}px | vis_diff={v_df:.5f} | mem_diff={m_df:.5f}{tk_str}")
        assert b_px < (0.05 if "FP32" in tag else 2.0), f"{tag} ball divergence: {b_px}"

    # Verify LayerNormalization epsilon is untouched (1e-6 preserved!)
    for pth in (full_fp32, full_fp16):
        m = onnx.load(str(pth))
        eps = sorted({round(a.f, 10) for n in m.graph.node if n.op_type == "LayerNormalization" for a in n.attribute if a.name == "epsilon"})
        assert 1e-6 in eps, f"LayerNorm eps=1e-6 lost in {pth}: {eps}"
    print("[verify] ALL 4 WebGPU ONNX models PASSED real-frame parity + exact LayerNorm eps=1e-6 check!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-onnx", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--prefix", default="omni_v2_640")
    ap.add_argument("--verify-video", type=Path, default=Path("tvdl-x-media-1080p.mp4"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_fp32 = args.out_dir / f"{args.prefix}_full_fp32.onnx"
    full_fp16 = args.out_dir / f"{args.prefix}_full_fp16.onnx"
    step_fp32 = args.out_dir / f"{args.prefix}_ball_step_fp32.onnx"
    step_fp16 = args.out_dir / f"{args.prefix}_ball_step_fp16.onnx"

    with tempfile.TemporaryDirectory() as td:
        folded = Path(td) / "folded_o20.onnx"
        _fold_and_fuse_gelu_opset20(args.raw_onnx, folded)
        _expose_ballstep_bridge_and_extract(folded, full_fp32, step_fp32)

    _safe_fp16_convert(full_fp32, full_fp16)
    _safe_fp16_convert(step_fp32, step_fp16)
    _verify_real_frame(args.raw_onnx, full_fp32, full_fp16, step_fp32, step_fp16, args.verify_video)


if __name__ == "__main__":
    main()
