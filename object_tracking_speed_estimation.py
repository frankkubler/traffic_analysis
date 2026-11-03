
import os
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # cv2's bundled Qt has no wayland plugin
warnings.filterwarnings("ignore", category=FutureWarning, module="trackers")

from vidgear.gears import CamGear
import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker, SORTTracker, BoTSORTTracker, CBIoUTracker, OCSORTTracker

from collections import defaultdict, deque
from ultralytics import YOLO
from PIL import ImageFont, ImageDraw, Image
import time

_FONT_PATH = "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf"
try:
    _font_title = ImageFont.truetype(_FONT_PATH, 15)
    _font_body = ImageFont.truetype(_FONT_PATH, 13)
except OSError:
    _font_title = _font_body = ImageFont.load_default()


def main():

    def video_manifest_extractor(source):
        """
        Function to extract metadata from a YouTube video source
          and find the desired resolution URL.

        Parameters:
        source (str): Video source URL (ex. "<https://youtu.be/bvetuLwJIkA>")

        Returns:
        str: Desired resolution video URL
        """
        stream = CamGear(source=source, stream_mode=True, logging=True,
                         time_delay=0).start()
        try:
            video_metadata = stream.ytv_metadata

            print(video_metadata.keys())
            print(video_metadata["fps"])
            print(video_metadata["format"])
            print(video_metadata["format_index"])

            resolutions = [format["resolution"] for format in video_metadata["formats"]]
            for res in resolutions:
                print(res)

            resolution_desiree = '1280x720'
            for format in video_metadata["formats"]:
                if format["resolution"] == resolution_desiree:
                    VIDEO = format["url"]
                    return VIDEO
        finally:
            # only the metadata is needed here: left running, the gear keeps a
            # reader thread pulling the stream for the whole session
            stream.stop()

    source = "https://youtu.be/z545k7Tcb5o"
    VIDEO = video_manifest_extractor(source)
    print(VIDEO)

    # Load OpenVINO model for better performance
    # The .pt weights were only loaded to read the COCO class names once; the
    # ones selected below are 2 car, 3 motorcycle, 5 bus, 7 truck. Keeping the
    # load would pull a 21 MB checkpoint (and PyTorch) on every start.
    # MODEL = "models/yolov8s.pt"
    # MODEL = "models/yolo11s.pt"
    # MODEL = "models/yolo26s.pt"
    # model = YOLO(MODEL)
    # CLASS_NAMES_DICT = model.model.names
    # print(CLASS_NAMES_DICT)

    # model_openvino = YOLO("models/yolov8s_openvino_model/", task="detect")
    # model_openvino = YOLO("models/yolo11s_openvino_model", task='detect')
    model_openvino = YOLO("models/yolo26s_openvino_model", task='detect')
    colors = sv.ColorPalette.LEGACY

    video_info = sv.VideoInfo.from_video_path(VIDEO)

    # Calculate the scaling coefficient based on the video width and
    #  the desired output width (1280)
    coef = video_info.width / 1280
    # print(coef)

    # polygon design
    #  ----> x
    # |         (x4,y4)   (x3,y3)
    # |              +-------+
    #               +-------+
    # y            +-------+
    #         (x1,y1)    (x2,y2)

    # 3 polygons so 3 values in each coordinate from left to right 
    #    [zone1,zone2, zone3]
    x1 = [-160, -25, 971]
    y1 = [405, 710, 671]
    x2 = [112, 568, 1480]
    y2 = [503, 710, 671]
    x3 = [557, 706, 874]
    y3 = [195, 212, 212]
    x4 = [411, 569, 749]
    y4 = [195, 212, 212]

    # Scale coordinates according to the video flow and the 
    # aspect ratio of the displayed video
    x1, y1, x2, y2, x3, y3, x4, y4 = map(
        lambda vals: list(map(lambda val: val * coef, vals)),
        [x1, y1, x2, y2, x3, y3, x4, y4]
    )

    # Find the centroid or third point from top of the polygon
    # e.g.: ((x1 + 2* x4) / 3) for drawing counting lines
    x14 = list(map(lambda x1, x4: (x1 + 2 * x4) / 3, x1, x4))
    y14 = list(map(lambda y1, y4: (y1 + 2 * y4) / 3, y1, y4))
    x23 = list(map(lambda x2, x3: (x2 + 2 * x3) / 3, x2, x3))
    y23 = list(map(lambda y2, y3: (y2 + 2 * y3) / 3, y2, y3))

    # Polygon zones defined from left to right (make sure in the same order
    #  as the linezone)
    polygons = [
        np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], dtype=np.int32)
        for x1, y1, x2, y2, x3, y3, x4, y4
        in zip(x1, y1, x2, y2, x3, y3, x4, y4)
    ]
    # initialize our zones
    zones = [
        sv.PolygonZone(
            polygon=polygon,
            # frame_resolution_wh=video_info.resolution_wh
        )
        for polygon
        in polygons
    ]
    zone_annotators = [
        sv.PolygonZoneAnnotator(
            zone=zone,
            color=colors.by_idx(index),
            thickness=2,
            text_thickness=1,
            text_scale=0.5,
        )
        for index, zone
        in enumerate(zones)
    ]
    label_annotators = [
        sv.LabelAnnotator(
            text_position=sv.Position.TOP_CENTER,
            color=colors.by_idx(index),
            text_thickness=1,
            text_scale=0.5,
        )
        for index
        in range(len(zones))
    ]
    box_annotators = [
        sv.BoxAnnotator(
            color=colors.by_idx(index),
            thickness=1,
            # text_thickness=1,
            # text_scale=0.5
            )
        for index
        in range(len(polygons))
    ]
    # box_annotators = [
    #     sv.BoundingBoxAnnotator(
    #         color=colors.by_idx(index),
    #         thickness=1,
    #         )
    #     for index
    #     in range(len(polygons))
    # ]

    trace_annotators = [
        sv.TraceAnnotator(
            color=colors.by_idx(index),
            thickness=1,
            trace_length=video_info.fps * 1.5,
            position=sv.Position.BOTTOM_CENTER,
            )
        for index
        in range(len(polygons))
    ]
    lines_start = [
        sv.Point(x14, y14)
        for x14, y14
        in zip(x14, y14)
    ]
    lines_end = [
        sv.Point(x23, y23)
        for x23, y23
        in zip(x23, y23)
    ]
    positions = [
        (sv.Position.CENTER, sv.Position.CENTER),
        (sv.Position.CENTER, sv.Position.CENTER),
        (sv.Position.CENTER, sv.Position.CENTER),
    ]
    line_zones = [
        sv.LineZone(start=line_start, end=line_end,
                    triggering_anchors=position)
        for line_start, line_end, position
        in zip(lines_start, lines_end, positions)
    ]
    # for automatic line zone annotator not use here want to use a custom one
    line_zone_annotators = [
        sv.LineZoneAnnotator(thickness=1,
                             color=colors.by_idx(index),
                             text_thickness=1,
                             text_scale=0.5,
                             text_offset=4)
        for index
        in range(len(line_zones))
    ]
    # couting line zone text position
    # text_pos = [
    #     sv.Point(x=100, y=320),
    #     sv.Point(x=700, y=320),
    #     sv.Point(x=1077, y=320)
    # ]
    # initialyze ByteTracker
    # tracker = SORTTracker(
    #     track_activation_threshold=0.25,
    #     lost_track_buffer=100,
    #     minimum_iou_threshold=0.8,
    #     frame_rate=video_info.fps
    # )

    # tracker = BoTSORTTracker(track_activation_threshold=0.25,
    #     lost_track_buffer=100,
    #     minimum_iou_threshold=0.8,
    #     frame_rate=video_info.fps)
    # tracker = CBIoUTracker(track_activation_threshold=0.25,
    #     lost_track_buffer=100,
    #     minimum_iou_threshold=0.8,
    #     frame_rate=video_info.fps)
    # tracker = OCSORTTracker()

    # minimum_iou_threshold must stay low: at 0.8 a vehicle moving more than a
    # few percent of its box width per frame is never associated, so its track is
    # never confirmed and keeps the placeholder id -1 for good.
    tracker = ByteTrackTracker(
        track_activation_threshold=0.25,
        lost_track_buffer=100,
        minimum_iou_threshold=0.3,
        frame_rate=video_info.fps
    )

    fps_monitor = sv.FPSMonitor()
    # heat_map = sv.HeatMapAnnotator()
    # smoother = sv.DetectionsSmoother()
    # intialize the source coordinate for speed estimation
    SOURCES = np.array([[
        [x4[0], y4[0]],
        [x3[0], y3[0]],
        [x2[0], y2[0]],
        [x1[0], y1[0]]

    ], [[x4[1], y4[1]],
        [x3[1], y3[1]],
        [x2[1], y2[1]],
        [x1[1], y1[1]]],
          [[x4[2], y4[2]],
           [x3[2], y3[2]],
           [x2[2], y2[2]],
           [x1[2], y1[2]]
           ]
           ])
    # initialize Target real(in meters) coordinate 
    # zone1 in meters
    TARGET_WIDTH = 6
    TARGET_HEIGHT = 75
    TARGETS = np.array([
        [0, 0],
        [TARGET_WIDTH - 1, 0],
        [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
        [0, TARGET_HEIGHT - 1],
    ])
    # zone 2 in meters
    TARGET_WIDTH = 6
    TARGET_HEIGHT = 85
    TARGETS = np.append(TARGETS, np.array([
        [0, 0],
        [TARGET_WIDTH - 1, 0],
        [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
        [0, TARGET_HEIGHT - 1],
    ]), axis=0)
    # zone3 in meters
    TARGET_WIDTH = 6
    TARGET_HEIGHT = 80
    TARGETS = np.append(TARGETS, np.array([
        [0, 0],
        [TARGET_WIDTH - 1, 0],
        [TARGET_WIDTH - 1, TARGET_HEIGHT - 1],
        [0, TARGET_HEIGHT - 1],
    ]), axis=0)

    TARGETS = TARGETS.reshape(3, 4, 2)
    # (largeur, longueur) de chaque zone, en metres, relues depuis TARGETS
    ZONE_SIZES = [(int(t[1][0]) + 1, int(t[2][1]) + 1) for t in TARGETS]
    # class searching transformation matrix between
    #  SOURCE and TARGET to get speed estimation

    class ViewTransformer:

        def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
            source = source.astype(np.float32)
            target = target.astype(np.float32)
            self.m = cv2.getPerspectiveTransform(source, target)

        def transform_points(self, points: np.ndarray) -> np.ndarray:
            if points.size == 0:
                return points

            reshaped_points = points.reshape(-1, 1, 2).astype(np.float32)
            transformed_points = cv2.perspectiveTransform(
                    reshaped_points, self.m)
            return transformed_points.reshape(-1, 2)

    # create the transformers matrix for each zone
    view_transformers = [
        ViewTransformer(source=s, target=t)
        for s, t
        in zip(SOURCES, TARGETS)
    ]
    # car, motorcycle, bus, truck from coco classes
    selected_classes = [2, 3, 5, 7] 
    # initialize the dictionary that we 
    # will use to store the coordinates for each zone
    coordinates = defaultdict(lambda: deque(maxlen=30))
    coordinates = np.append(coordinates, defaultdict(lambda: deque(maxlen=30)))
    coordinates = np.append(coordinates, defaultdict(lambda: deque(maxlen=30)))
    # Timestamps réels (live stream) — parallèles aux coordonnées
    timestamps = defaultdict(lambda: deque(maxlen=30))
    timestamps = np.append(timestamps, defaultdict(lambda: deque(maxlen=30)))
    timestamps = np.append(timestamps, defaultdict(lambda: deque(maxlen=30)))

    # Speed limits per zone (km/h)
    SPEED_LIMITS = [110, 110, 70]
    # Cumulative count of speeding vehicles per zone
    speeding_counts = [0, 0, 0]
    # Track already-counted tracker IDs per zone to avoid double-counting
    speeding_tracker_ids = [set(), set(), set()]
    # Max speed observed per zone and overall
    max_speeds = [0.0, 0.0, 0.0]
    max_speed_global = [0.0]  # list to allow mutation inside nested function
    # Speed samples history per zone and per tracker_id — used to compute peak speed
    speed_samples = [defaultdict(lambda: deque(maxlen=30)) for _ in range(3)]
    # Minimum observation window before a speed means anything: below that, the
    # metre-rounding of the projected coordinates alone fabricates tens of km/h.
    MIN_ELAPSED = 0.3
    # Above this, the sample comes from a mixed-up track or a detection jump.
    MAX_PLAUSIBLE_SPEED = 250
    # Plausible samples required before a vehicle is counted as speeding.
    MIN_SAMPLES_FOR_SPEEDING = 3
    # Housekeeping: this stream yields ~5000 new tracker ids per hour, each one
    # holding three 30-slot deques. Without eviction they pile up for the whole
    # session (~550 MB a day). An id unseen for that long will not come back.
    STALE_AFTER = 30.0
    _last_purge = [time.time()]

    # ---- Vue en plan --------------------------------------------------------
    # L'homographie de chaque zone donne deja la position metrique (x, y) de
    # chaque vehicule ; seule la composante y servait, pour la vitesse. La vue
    # en plan ne fait que dessiner ces memes coordonnees vues du dessus.
    PLAN_MARGIN = 12         # marge interieure du bandeau, en pixels
    # Echelle longitudinale : la zone la plus longue occupe toute la largeur
    # de l'image.
    PLAN_PX_PER_M_X = ((video_info.width - 2 * PLAN_MARGIN)
                       / max(lg for _, lg in ZONE_SIZES))
    # Echelle laterale, volontairement plus serree : a l'echelle longitudinale,
    # les trois pistes feraient 336 px de haut et la derniere sortirait de
    # l'ecran. Le plan est donc dilate dans le sens de la marche.
    PLAN_PX_PER_M_Y = 7
    # Au-dela de ce delai sans nouvelle detection, un vehicule n'est plus
    # dessine : la purge, elle, ne passe que toutes les STALE_AFTER secondes et
    # laisserait des points immobiles longtemps apres le passage.
    PLAN_FRESH = 1.0
    PLAN_LABEL_H = 16        # hauteur reservee au libelle de chaque piste
    PLAN_TRACE = 14          # points de trajectoire gardes par vehicule
    plan_tracks = [defaultdict(lambda: deque(maxlen=PLAN_TRACE))
                   for _ in range(3)]
    _plan_bg = [None]        # fond statique, calcule une seule fois

    def _plan_geometry():
        """Taille du bandeau et origine ecran de chaque piste."""
        w = PLAN_MARGIN * 2 + int(max(lg for _, lg in ZONE_SIZES)
                                  * PLAN_PX_PER_M_X)
        y, origins = PLAN_MARGIN, []
        for lw, _ in ZONE_SIZES:
            y += PLAN_LABEL_H
            origins.append((PLAN_MARGIN, y))
            y += int(lw * PLAN_PX_PER_M_Y)
        return w, y + PLAN_MARGIN, origins

    def _plan_background():
        """Chaussee de chaque zone, a l'echelle, graduee tous les 20 m."""
        w, h, origins = _plan_geometry()
        bg = np.full((h, w, 3), 18, dtype=np.uint8)
        for i, ((lw, lg), (x0, y0)) in enumerate(zip(ZONE_SIZES, origins)):
            c = colors.by_idx(i)
            bgr = (c.b, c.g, c.r)
            pw, ph = int(lg * PLAN_PX_PER_M_X), int(lw * PLAN_PX_PER_M_Y)
            cv2.rectangle(bg, (x0, y0), (x0 + pw, y0 + ph), (38, 38, 38), -1)
            cv2.rectangle(bg, (x0, y0), (x0 + pw, y0 + ph), bgr, 1)
            for m in range(0, lg + 1, 20):
                x = x0 + int(m * PLAN_PX_PER_M_X)
                cv2.line(bg, (x, y0), (x, y0 + ph), (62, 62, 62), 1)
                cv2.putText(bg, f"{m} m", (x + 4, y0 + ph - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
            direction = "Dir. West" if i == 0 else "Dir. East"
            cv2.putText(bg, f"Zone {i + 1} - {direction} - {lg} m - "
                            f"max {SPEED_LIMITS[i]} km/h",
                        (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1)
        return bg

    def draw_plan_view():
        """Bandeau vu du dessus : un point par vehicule a sa position reelle.

        Rouge des que le pic mesure depasse la limite de la zone. La trainee
        est la trajectoire metrique recente, pas un lissage d'image.
        """
        if _plan_bg[0] is None:
            _plan_bg[0] = _plan_background()
        plan = _plan_bg[0].copy()
        now = time.time()
        _, _, origins = _plan_geometry()
        for i, ((lw, lg), (x0, y0)) in enumerate(zip(ZONE_SIZES, origins)):
            for tid, track in plan_tracks[i].items():
                ts = timestamps[i].get(tid)
                if not track or not ts or now - ts[-1] > PLAN_FRESH:
                    continue
                # L'axe lateral est retourne pour que le plan se lise comme
                # l'image : le vehicule en haut d'une piste est celui le plus a
                # droite a l'ecran. Pris tel quel, xm = 0 tombe du cote gauche
                # de l'image et la correspondance s'inverse.
                # Le demi-metre ajoute recentre la voie dans sa piste : la
                # coordonnee utile va de 0 a lw - 1 pour une piste haute de lw.
                pts = []
                for xm, ym in track:
                    avance = min(max(ym, 0), lg) * PLAN_PX_PER_M_X
                    lateral = lw - 1 - min(max(xm, 0), lw - 1) + 0.5
                    pts.append((x0 + int(avance),
                                y0 + int(lateral * PLAN_PX_PER_M_Y)))
                for a, b in zip(pts, pts[1:]):
                    cv2.line(plan, a, b, (70, 70, 70), 1)
                samples = speed_samples[i].get(tid)
                peak = max(samples) if samples else 0.0
                speeding = peak > SPEED_LIMITS[i]
                col = (60, 60, 235) if speeding else (120, 220, 120)
                cv2.circle(plan, pts[-1], 4, col, -1)
                # seules les infractions sont chiffrees : au-dela, les
                # etiquettes se recouvrent des que le trafic est dense
                if speeding:
                    cv2.putText(plan, f"{int(peak)} km/h",
                                (pts[-1][0] - 14, pts[-1][1] - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
        return plan

    # Cache: stores (key, panel_bgr, panel_alpha_f) to avoid re-rendering every frame
    _panel_cache = [None, None, None]

    def _render_panel(speed_limits: list, counts: list,
                      zone_max_speeds: list, global_max: float):
        """Render the stats panel once as (bgr_array, alpha_float_array) via PIL.

        Only called when stats actually change; result is cached.
        """
        panel_w, line_h, padding = 295, 24, 10
        n_lines = 1 + len(speed_limits) + 1 + 1
        panel_h = padding * 2 + n_lines * line_h + (n_lines - 1) * 2

        pil_panel = Image.new("RGBA", (panel_w, panel_h), (10, 10, 10, 145))
        draw = ImageDraw.Draw(pil_panel)

        draw.text((padding, padding), "Dépassements vitesse",
                  font=_font_title, fill=(255, 255, 255, 255))

        for idx, (limit, count, zmax) in enumerate(
            zip(speed_limits, counts, zone_max_speeds)
        ):
            c = colors.by_idx(idx)
            y = padding + (idx + 1) * (line_h + 2)
            text = f"Zone {idx + 1} (>{limit} km/h) : {count} veh.  max {int(zmax)} km/h"
            draw.text((padding, y), text, font=_font_body, fill=(c.r, c.g, c.b, 255))

        sep_y = padding + (len(speed_limits) + 1) * (line_h + 2)
        draw.line([(padding, sep_y), (panel_w - padding, sep_y)],
                  fill=(180, 180, 180, 200), width=1)
        draw.text((padding, sep_y + 5), f"Max globale : {int(global_max)} km/h",
                  font=_font_title, fill=(0, 215, 255, 255))

        arr = np.array(pil_panel)                           # H×W×4  uint8 RGBA
        panel_rgb = arr[:, :, :3][:, :, ::-1].copy()       # RGB → BGR
        panel_alpha = (arr[:, :, 3:] / 255.0).astype(np.float32)  # H×W×1 [0,1]
        return panel_rgb, panel_alpha, panel_w, panel_h

    def draw_speed_stats(
        frame: np.ndarray,
        speed_limits: list,
        counts: list,
        zone_max_speeds: list,
        global_max: float,
    ) -> np.ndarray:
        """Composite the cached stats panel onto the frame using numpy alpha-blending.

        PIL is only called when the stats data actually changes (rare), making
        per-frame cost a simple numpy slice operation instead of two full-frame
        colour conversions.
        """
        key = (tuple(counts), tuple(int(z) for z in zone_max_speeds), int(global_max))
        if _panel_cache[0] != key:
            panel_bgr, panel_alpha, pw, ph = _render_panel(
                speed_limits, counts, zone_max_speeds, global_max)
            _panel_cache[0] = key
            _panel_cache[1] = panel_bgr
            _panel_cache[2] = (panel_alpha, pw, ph)

        panel_bgr = _panel_cache[1]
        panel_alpha, pw, ph = _panel_cache[2]

        h, w = frame.shape[:2]
        x0, y0 = w - pw - 10, 10
        roi = frame[y0:y0 + ph, x0:x0 + pw].astype(np.float32)
        frame[y0:y0 + ph, x0:x0 + pw] = (
            roi * (1.0 - panel_alpha) + panel_bgr.astype(np.float32) * panel_alpha
        ).astype(np.uint8)
        return frame

    # frame processing

    def process_frame(frame: np.ndarray) -> np.ndarray:
        speed_labels = [], [], []
        # Intel iGPU via OpenVINO: raw outputs checked against the CPU ones — no
        # NaN, class scores agree within 4e-4, the rest is FP16 rounding. The old
        # IGC kernel error (V37/V38 register overlap, NaN outputs) no longer
        # reproduces with openvino 2026.4.
        results = model_openvino(frame, imgsz=640, verbose=False,
                            device="intel:gpu")[0]
        # results = model(frame)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = detections[np.isin(detections.class_id, selected_classes)] # filer on selected classes
        detections = tracker.update(detections)
        # Unconfirmed tracks all share the id -1, so keeping them would pile the
        # trajectories of unrelated vehicles into a single coordinate bucket.
        detections = detections[detections.tracker_id != -1]
        # detections = smoother.update_with_detections(detections)

        # copy frame before annotate                     
        annotated_frame = frame.copy()

        for i, (zone,
                zone_annotator,
                box_annotator,
                trace_annotator,
                line_zone,
                line_zone_annotator,
                label_annotator,
                line_start,
                line_end,
                view_transformer,
                speed_label,
                    coordinate,
                    timestamp,
                    plan_track) in enumerate(zip(
                    zones,
                    zone_annotators,
                    box_annotators,
                    trace_annotators,
                    line_zones,
                    line_zone_annotators,
                    label_annotators,
                    lines_start,
                    lines_end,
                    view_transformers,
                    speed_labels,
                    coordinates,
                    timestamps,
                    plan_tracks)):
            mask = zone.trigger(detections=detections)
            detections_filtered = detections[mask]
            points = detections_filtered.get_anchors_coordinates(
                    anchor=sv.Position.BOTTOM_CENTER)
            # Intégrer le transformateur de vue dans un pipeline de détection existant
            points_m = view_transformer.transform_points(points=points)
            points = points_m.astype(int)
            for tracker_id, [_, y], (xm, ym) in zip(
                    detections_filtered.tracker_id, points, points_m):
                coordinate[tracker_id].append(y)
                timestamp[tracker_id].append(time.time())
                # position non arrondie : sur 6 m de large, l'arrondi au metre
                # ne laisserait que six positions laterales a la vue en plan
                plan_track[tracker_id].append((xm, ym))

            # wait to have enough data (au moins 2 points et MIN_ELAPSED écoulées)
            for tracker_id in detections_filtered.tracker_id:
                samples = speed_samples[i][tracker_id]
                elapsed = (timestamp[tracker_id][-1] - timestamp[tracker_id][0]
                           if len(timestamp[tracker_id]) >= 2 else 0.0)
                if elapsed < MIN_ELAPSED:
                    # Keep showing the peak already measured, if there is one
                    speed_label.append(
                        f"{int(max(samples))} km/h" if samples else f"#{tracker_id}")
                    continue

                coordinate_start = coordinate[tracker_id][0]
                coordinate_end = coordinate[tracker_id][-1]
                distance = abs(coordinate_end - coordinate_start)
                speed = distance / elapsed * 3.6
                # Accumulate speed samples and derive peak speed for this vehicle
                if speed <= MAX_PLAUSIBLE_SPEED:
                    samples.append(speed)
                if not samples:
                    speed_label.append(f"#{tracker_id}")
                    continue

                peak_speed = max(samples)
                speed_label.append(f"{int(peak_speed)} km/h")
                # Update max speeds using peak speed
                if peak_speed > max_speeds[i]:
                    max_speeds[i] = peak_speed
                if peak_speed > max_speed_global[0]:
                    max_speed_global[0] = peak_speed
                # Count speeding vehicles once, based on peak speed
                if (peak_speed > SPEED_LIMITS[i]
                        and len(samples) >= MIN_SAMPLES_FOR_SPEEDING
                        and tracker_id not in speeding_tracker_ids[i]):
                    speeding_tracker_ids[i].add(tracker_id)
                    speeding_counts[i] += 1
            # labels = [
            # f"#{tracker_id} "
            # for _,_,_,_,tracker_id in detections_filtered]
            line_zone.trigger(detections=detections_filtered)

            annotated_frame = sv.draw_line(scene=annotated_frame,
                                           start=line_start,
                                           end=line_end,
                                           color=colors.by_idx(i))
            # annotated_frame = zone_annotator.annotate(scene=annotated_frame,
            #  label=f"Dir. Ouest : {i+random.randint(0,100)}")
            direction_label = "Dir. West" if i == 0 else "Dir. East"
            total_count = line_zone.in_count + line_zone.out_count
            annotated_frame = zone_annotator.annotate(
                scene=annotated_frame,
                label=f"{direction_label} : {total_count}")

            annotated_frame = label_annotator.annotate(
                scene=annotated_frame,
                detections=detections_filtered,
                labels=speed_label)

            # annotated_frame=line_zone_annotator.annotate(
            # annotated_frame,line_counter=line_zone )
            annotated_frame = box_annotator.annotate(
                scene=annotated_frame,
                detections=detections_filtered)

            annotated_frame = trace_annotator.annotate(
                scene=annotated_frame,
                detections=detections_filtered)
            # print(f"Line Zone In Count: {line_zone.in_count}", {i: direction_label})
            # print(f"Line Zone Out Count: {line_zone.out_count}", {i: direction_label})
        # Drop the vehicles that left the scene. speeding_tracker_ids is kept
        # on purpose: it is one int per offending vehicle and it is what stops
        # the same vehicle being counted twice.
        if time.time() - _last_purge[0] > STALE_AFTER:
            _last_purge[0] = time.time()
            cutoff = _last_purge[0] - STALE_AFTER
            for coordinate, timestamp, samples, track in zip(
                    coordinates, timestamps, speed_samples, plan_tracks):
                stale = [tid for tid, ts in timestamp.items()
                         if not ts or ts[-1] < cutoff]
                for tid in stale:
                    timestamp.pop(tid, None)
                    coordinate.pop(tid, None)
                    samples.pop(tid, None)
                    track.pop(tid, None)

        draw_speed_stats(annotated_frame, SPEED_LIMITS, speeding_counts, max_speeds, max_speed_global[0])

        # Le plan est ajoute sous l'image plutot qu'incruste : il ne masque
        # ainsi aucune partie de la scene.
        plan = draw_plan_view()
        width = annotated_frame.shape[1]
        if plan.shape[1] < width:
            plan = np.hstack([plan, np.full(
                (plan.shape[0], width - plan.shape[1], 3), 18, dtype=np.uint8)])
        elif plan.shape[1] > width:
            plan = plan[:, :width]
        return np.vstack([annotated_frame, plan])
    # for direct show
    cap = cv2.VideoCapture(VIDEO)
    # fps = int(cap.get(cv2.CAP_PROP_FPS))
    fps = video_info.fps or cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"FPS: {fps}")
    print(f"image : {width}x{height}")

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            break
        # frame=cv2.resize(frame,(1280,720))
        show = process_frame(frame)
        fps_monitor.tick()
        current_fps = fps_monitor.fps
        fps_text = f"FPS: {current_fps:.0f}"
        cv2.putText(show, fps_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Counting - Speed Estimation", show)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        # Limiter les FPS à 25
        time.sleep(max(1/25 - (time.time() - start_time), 0))
    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
