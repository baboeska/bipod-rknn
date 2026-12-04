# Bipod Live v4.1 Configuration
# Tuned for reliable multi-camera operation on resource-constrained systems
# (e.g. AMD Ryzen 5 4650U, 8 GB RAM, OpenVINO CPU inference).

cameras:
  cam_10:
    source: "http://192.168.50.10:81/stream"
    # Optional per-camera overrides:
    # confidence: 0.45
    # interval: 1.5
    # tile_size: 640
    # classes: ["person", "car", "dog"]

  cam_20:
    source: "http://192.168.50.20:81/stream"

  cam_30:
    source: "http://192.168.50.30:81/stream"

  cam_40:
    source: "http://192.168.50.40:81/stream"

  cam_50:
    source: "http://192.168.50.50:81/stream"
    #confidence: 0.55
    #interval: 2

capture:
  open_timeout_ms: 10000
  read_timeout_ms: 10000

reconnection:
  enabled: true
  initial_delay: 1.0
  maximum_delay: 30.0
  backoff_multiplier: 2.0
  maximum_failed_reads: 5
  frozen_frame_timeout: 20.0
  stable_connection_reset: 60.0

detection:
  # OpenVINO directory or .pt/.onnx model path
  #model: "./yolo11s.rknn"
  # Use "cpu" for AMD/Intel OpenVINO CPU inference, or null for Ultralytics default
  #model: "./yolo26n-rk3568-int8.rknn"
  model: "yolo26n-rk3568-int8.rknn"  
  #model: "./yolo26s-rk3568-int8.rknn"
  device: "null"
  confidence: 0.4
  interval: 1.2
  imgsz: 640
  tile_size: 640
  tile_overlap: 128
  tile_nms_threshold: 0.50
  classes:
    - person
    - dog
    #- cat
    - bird
    - horse
    - sheep
    - cow
    - motorcycle
    - bicycle
    - car
    - truck
    - bus

tracking:
  reference_fps: 15
  lost_track_buffer: 30
  activation_threshold: 0.15
  minimum_consecutive_frames: 1
  minimum_iou_threshold: 0.20
  high_conf_det_threshold: 0.45

recording:
  output_dir: "Bipod_Events"
  fourcc: "mp4v"
  fps: 15
  prebuffer_seconds: 5.0
  # Keep conservative (64-128 MB per camera) on 8 GB RAM systems
  prebuffer_max_mb: 128
  post_event_seconds: 10.0
  max_event_seconds: 3600

storage:
  enabled: true
  max_size_gb: 10
  minimum_free_disk_gb: 1
  cleanup_trigger_percent: 95
  cleanup_target_percent: 85
  retention_days: 30
  cleanup_interval_minutes: 10

health:
  interval_seconds: 30
  model_load_timeout_seconds: 180
  inference_timeout_seconds: 90
  camera_frame_timeout_seconds: 45
  camera_restart_delay_seconds: 5
  inference_restart_delay_seconds: 5

logging:
  level: "INFO"
  max_bytes: 10000000
  backup_count: 5

meshtastic:
  enabled: false
  port: ""
  channel_index: 0
  classes: ["person"]
  cooldown_seconds: 60
  prefix: "Bipod"
