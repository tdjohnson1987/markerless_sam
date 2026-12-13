"""Export matched SAM keypoint and MHR-tracked lower-limb TRCs from notebook 03c."""
from pathlib import Path

import numpy as np


def _canonical_faces(faces):
    faces = np.sort(faces, axis=1)
    return faces[np.lexsort(faces.T[::-1])]


def _track_landmarks(vertices, reference_row, anchors):
    """Fit a proper rigid transform to the same mesh vertices in every frame."""
    ref = vertices[reference_row].astype(float)
    ref_centre = ref.mean(axis=0)
    ref -= ref_centre
    if np.linalg.matrix_rank(ref) < 2:
        raise ValueError("Reference mesh cluster needs non-collinear vertices.")

    result = np.full((len(vertices), len(anchors), 3), np.nan)
    rms = np.full(len(vertices), np.nan)
    for row, points in enumerate(vertices):
        if not np.isfinite(points).all():
            continue
        centre = points.mean(axis=0)
        centred = points - centre
        covariance = ref.T @ centred
        if np.linalg.matrix_rank(covariance) < 2:
            continue
        u, _, vt = np.linalg.svd(covariance)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rotation = u @ vt
        result[row] = (anchors - ref_centre) @ rotation + centre
        rms[row] = np.sqrt(np.mean(np.sum((ref @ rotation - centred) ** 2, axis=1)))
    return result, rms


def _write_trc(path, time, names, xyz, dt):
    rate = 1 / dt
    n = len(time)
    with path.open("w", encoding="utf-8") as file:
        file.write(f"PathFileType\t4\t(X/Y/Z)\t{path.name}\n")
        file.write("DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\t"
                   "OrigDataRate\tOrigDataStartFrame\tOrigNumFrames\n")
        file.write(f"{rate:.8f}\t{rate:.8f}\t{n}\t{len(names)}\tm\t{rate:.8f}\t1\t{n}\n")
        file.write("Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t\n")
        file.write("\t\t" + "\t".join(
            f"{axis}{j}" for j in range(1, len(names)+1) for axis in "XYZ"
        ) + "\n\n")
        for frame, (stamp, row) in enumerate(zip(time, xyz), start=1):
            values = "\t".join(f"{value:.8f}" for value in row.ravel())
            file.write(f"{frame}\t{stamp:.9f}\t{values}\n")


def export_paired_sam_trc(
    *, sam_path, template_path, faces_path, camera_data, train_ids,
    registration_model, lab_to_hu, offset_m, marker_map, output_dir, basename,
    comparison_window=None, reference_frame=None,
):
    """Use one calibration frame to anchor joint centres to tracked mesh clusters."""
    from src.kinetics_grf import apply_registration, check_time, sam_landmarks

    with np.load(sam_path, allow_pickle=False) as raw:
        vertices = raw["pred_vertices"]
        translation = np.asarray(raw["pred_cam_t"], dtype=float)
        if not np.array_equal(raw["frame_index"], camera_data["frame_index"]):
            raise ValueError("Mesh and registered keypoint frame IDs differ.")
        if not np.allclose(raw["time_ms"] / 1000, camera_data["t_video_s"], rtol=0, atol=1e-8):
            raise ValueError("Mesh and registered keypoint video timestamps differ.")
    with np.load(template_path, allow_pickle=False) as template:
        template_faces = template["faces"]
        joint_names = template["joint_names"].astype(str)
        indices, weights = template["skin_indices"], template["skin_weights"]
    faces = np.load(faces_path, allow_pickle=False)
    if not np.array_equal(_canonical_faces(faces), _canonical_faces(template_faces)):
        raise ValueError("SAM faces and MHR template faces use different topology.")

    time = check_time(camera_data["t_lab_s"])
    if translation.shape != (len(time), 3) or vertices.shape != (len(time), len(weights), 3):
        raise ValueError("Posed mesh and MHR skinning arrays have incompatible dimensions.")
    if indices.shape != weights.shape or np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("Invalid MHR skinning indices or weights.")
    if np.any((weights > 0) & ((indices < 0) | (indices >= len(joint_names)))):
        raise ValueError("An active MHR skinning index is outside the joint table.")

    rotation, offset = np.asarray(lab_to_hu, float), np.asarray(offset_m, float)
    if (rotation.shape != (3, 3) or offset.shape != (3,)
        or not np.isfinite(offset).all()
        or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-6)):
        raise ValueError("Supply the verified lab-to-Hu rotation and translation.")

    source = sam_landmarks(camera_data["joints_camera"], camera_data["names"])
    labels = list(marker_map)
    names = list(marker_map.values())
    keypoints = np.stack([source[name] for name in names], axis=1)
    mesh = keypoints.copy()  # The same two shoulder trajectories support both fits.

    clusters = {}
    foot_parts = ("foot", "talocrural", "subtalar", "transversetarsal", "ball")
    for side in ("l", "r"):
        for segment, joints, targets in (
            ("thigh", [f"{side}_upleg"], ("hip",)),
            ("shank", [f"{side}_lowleg"], ("knee", "ankle")),
            ("foot", [f"{side}_{part}" for part in foot_parts], ("heel", "toe")),
        ):
            columns = [names.index(f"{side}_{target}") for target in targets
                       if f"{side}_{target}" in names]
            if not columns:
                continue
            if segment == "thigh":
                joint_ids = np.flatnonzero(np.char.startswith(joint_names, f"{side}_upleg"))
            else:
                joint_ids = np.flatnonzero(np.isin(joint_names, joints))    
            membership = np.sum(np.where(np.isin(indices, joint_ids), weights, 0), axis=1)
            ids = np.flatnonzero(membership >= 0.5)
            if len(ids) < 3:
                raise ValueError(f"No usable MHR cluster for {side} {segment}. Check template joint names.")
            clusters[f"{side}_{segment}"] = (ids, columns)

    candidate_rows = np.asarray(train_ids, dtype=int)
    if reference_frame is not None:
        candidate_rows = candidate_rows[camera_data["frame_index"][candidate_rows] == reference_frame]
    cluster_ids = np.unique(np.concatenate([ids for ids, _ in clusters.values()]))
    candidate_rows = candidate_rows[
        np.isfinite(keypoints[candidate_rows]).all(axis=(1, 2))
        & np.isfinite(vertices[candidate_rows][:, cluster_ids]).all(axis=(1, 2))
    ]
    if not len(candidate_rows):
        raise ValueError("Choose a calibration frame with complete keypoints and mesh vertices.")
    ref_row = int(candidate_rows[0])

    cluster_rms = {}
    for name, (ids, columns) in clusters.items():
        posed = vertices[:, ids].astype(float) + translation[:, None, :]
        mesh[:, columns], cluster_rms[name] = _track_landmarks(posed, ref_row, keypoints[ref_row, columns])

    def to_hu(points):
        return apply_registration(points, registration_model) @ rotation.T + offset

    both = np.isfinite(keypoints).all(axis=(1, 2)) & np.isfinite(mesh).all(axis=(1, 2))
    dt = float(np.median(np.diff(time)))
    good = np.flatnonzero(both)
    breaks = np.flatnonzero((np.diff(good) != 1) | (np.diff(time[good]) > 1.5 * dt)) + 1
    runs = [rows for rows in np.split(good, breaks) if len(rows) >= 3]
    if comparison_window is not None:
        start, end = comparison_window
        runs = [rows for rows in runs if time[rows[0]] <= start and time[rows[-1]] >= end]
    if not runs:
        raise ValueError("No complete shared span covers the requested interval.")
    segment = max(runs, key=len)
    original_time = time[segment]
    count = int(np.floor((original_time[-1] - original_time[0]) / dt + 1e-8)) + 1
    grid = original_time[0] + np.arange(count) * dt
    if count < 3 or (comparison_window is not None and grid[-1] < comparison_window[1] - 1e-8):
        raise ValueError("The regularized shared time grid is too short for the requested interval.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for branch, points in (("keypoints", keypoints), ("mhr_lower_limb", mesh)):
        flat = to_hu(points[segment]).reshape(len(segment), -1)
        resampled = np.column_stack([np.interp(grid, original_time, values) for values in flat.T])
        path = output_dir / f"{basename}_{branch}.trc"
        _write_trc(path, grid, labels, resampled.reshape(-1, len(labels), 3), dt)
        paths[branch] = path

    print(f"Reference video frame {camera_data['frame_index'][ref_row]} at {time[ref_row]:.3f} s")
    print(f"Shared grid: {count} samples at {1/dt:.2f} Hz, {grid[0]:.3f}–{grid[-1]:.3f} s")
    for name, rms in cluster_rms.items():
        p95 = 1000 * registration_model["scale"] * np.percentile(rms[segment], 95)
        print(f"{name}: {len(clusters[name][0])} vertices, 95th-percentile rigid-fit RMS {p95:.1f} mm")
    for path in paths.values():
        print(path)
    return paths
