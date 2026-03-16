#!/usr/bin/env python
import argparse
import os

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import default_argument_parser, default_setup, hooks, launch
from detectron2.evaluation import verify_results
from detectron2.utils.logger import setup_logger

from opendet2 import OpenDetTrainer, add_opendet_config, builtin


def _extend_parser():
    parser = default_argument_parser()
    parser.add_argument("--train-json", default="")
    parser.add_argument("--train-image-root", default="")
    parser.add_argument("--val-json", default="")
    parser.add_argument("--val-image-root", default="")
    parser.add_argument("--train-name", default="opdet_train")
    parser.add_argument("--val-name", default="opdet_val")
    parser.add_argument("--class-names", nargs="*", default=None)
    parser.add_argument("--known-category-ids", nargs="*", type=int, default=None)
    parser.add_argument("--num-known-classes", type=int, default=None)
    parser.add_argument("--with-unknown", action="store_true", help="Expose an explicit unknown class during eval/train.")
    return parser


def _maybe_register_dataset(name, json_file, image_root, class_names=None):
    if not json_file:
        return False
    register_coco_instances(name, {}, json_file, image_root)
    if class_names is not None:
        from detectron2.data import MetadataCatalog

        MetadataCatalog.get(name).thing_classes = class_names
    return True


def setup(args):
    cfg = get_cfg()
    add_opendet_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    train_registered = _maybe_register_dataset(args.train_name, args.train_json, args.train_image_root, args.class_names)
    val_registered = _maybe_register_dataset(args.val_name, args.val_json, args.val_image_root, args.class_names)

    cfg.defrost()
    if train_registered:
        cfg.DATASETS.TRAIN = (args.train_name,)
    if val_registered:
        cfg.DATASETS.TEST = (args.val_name,)

    if args.known_category_ids:
        cfg.OPDET.DATA.KNOWN_CATEGORY_IDS = list(args.known_category_ids)
        if args.num_known_classes is None:
            cfg.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES = len(args.known_category_ids)

    if args.num_known_classes is not None:
        cfg.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES = args.num_known_classes

    if args.with_unknown:
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = cfg.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES + 1
    else:
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = max(cfg.MODEL.ROI_HEADS.NUM_CLASSES, cfg.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES + 1)

    if "RetinaNet" in cfg.MODEL.META_ARCHITECTURE:
        cfg.MODEL.RETINANET.NUM_KNOWN_CLASSES = cfg.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES

    if cfg.OUTPUT_DIR == "./output":
        config_name = os.path.basename(args.config_file).split(".yaml")[0]
        cfg.OUTPUT_DIR = os.path.join(cfg.OUTPUT_DIR, config_name)

    cfg.freeze()
    default_setup(cfg, args)
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="opendet2")
    return cfg


def main(args):
    cfg = setup(args)

    if args.eval_only:
        model = OpenDetTrainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(cfg.MODEL.WEIGHTS, resume=args.resume)
        res = OpenDetTrainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(OpenDetTrainer.test_with_TTA(cfg, model))
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = OpenDetTrainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    if cfg.TEST.AUG.ENABLED:
        trainer.register_hooks([hooks.EvalHook(0, lambda: trainer.test_with_TTA(cfg, trainer.model))])
    return trainer.train()


if __name__ == "__main__":
    args = _extend_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
