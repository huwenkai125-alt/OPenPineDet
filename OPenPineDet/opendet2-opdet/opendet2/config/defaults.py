from detectron2.config import CfgNode as CN


def add_opendet_config(cfg):
    _C = cfg

    # unknown probability loss
    _C.UPLOSS = CN()
    _C.UPLOSS.START_ITER = 100
    _C.UPLOSS.SAMPLING_METRIC = "min_score"
    _C.UPLOSS.TOPK = 3
    _C.UPLOSS.ALPHA = 1.0
    _C.UPLOSS.WEIGHT = 0.5

    # instance contrastive loss
    _C.ICLOSS = CN()
    _C.ICLOSS.OUT_DIM = 128
    _C.ICLOSS.QUEUE_SIZE = 256
    _C.ICLOSS.IN_QUEUE_SIZE = 16
    _C.ICLOSS.BATCH_IOU_THRESH = 0.5
    _C.ICLOSS.QUEUE_IOU_THRESH = 0.7
    _C.ICLOSS.TEMPERATURE = 0.1
    _C.ICLOSS.WEIGHT = 0.1

    # BNCA backbone options
    _C.BNCA = CN()
    _C.BNCA.ENABLED = False
    _C.BNCA.ADAPTIVE_KERNEL = True
    _C.BNCA.K_SIZE = 3
    _C.BNCA.GAMMA = 2.0
    _C.BNCA.B = 1.0

    # DCL = ICL + Focal Loss
    _C.DCL = CN()
    _C.DCL.ENABLED = False
    _C.DCL.REPLACE_CE_WITH_FOCAL = True
    _C.DCL.FOCAL_ALPHA = 0.25
    _C.DCL.FOCAL_GAMMA = 2.0
    _C.DCL.LAMBDA_ICL = 1.0
    _C.DCL.LAMBDA_FL = 1.0
    _C.DCL.LOG_COMPONENTS = True

    # custom data adaptation
    _C.OPDET = CN()
    _C.OPDET.DATA = CN()
    _C.OPDET.DATA.KNOWN_CATEGORY_IDS = []
    _C.OPDET.DATA.REMOVE_IMAGES_WITHOUT_KNOWN = True

    # register RoI output layer
    _C.MODEL.ROI_BOX_HEAD.OUTPUT_LAYERS = "FastRCNNOutputLayers"
    _C.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES = 20
    _C.MODEL.RETINANET.NUM_KNOWN_CLASSES = 20
    _C.MODEL.ROI_HEADS.VIS_IOU_THRESH = 1.0
    _C.MODEL.ROI_HEADS.COSINE_SCALE = 20

    # swin transformer
    _C.MODEL.SWINT = CN()
    _C.MODEL.SWINT.EMBED_DIM = 96
    _C.MODEL.SWINT.OUT_FEATURES = ["stage2", "stage3", "stage4", "stage5"]
    _C.MODEL.SWINT.DEPTHS = [2, 2, 6, 2]
    _C.MODEL.SWINT.NUM_HEADS = [3, 6, 12, 24]
    _C.MODEL.SWINT.WINDOW_SIZE = 7
    _C.MODEL.SWINT.MLP_RATIO = 4
    _C.MODEL.SWINT.DROP_PATH_RATE = 0.2
    _C.MODEL.SWINT.APE = False
    _C.MODEL.BACKBONE.FREEZE_AT = -1
    _C.MODEL.FPN.TOP_LEVELS = 2

    _C.SOLVER.OPTIMIZER = "SGD"
    _C.SOLVER.BETAS = (0.9, 0.999)
