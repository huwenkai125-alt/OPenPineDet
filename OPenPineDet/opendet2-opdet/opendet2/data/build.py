# Copyright (c) Facebook, Inc. and its affiliates.
import copy
import itertools
import logging

import torch
import torch.utils.data
from detectron2.config import configurable
from detectron2.data import (
    build_batch_data_loader,
    load_proposals_into_dataset,
    print_instances_class_histogram,
)
from detectron2.data.build import (
    filter_images_with_few_keypoints,
    filter_images_with_only_crowd_annotations,
    trivial_batch_collator,
)
from detectron2.data.catalog import DatasetCatalog, MetadataCatalog
from detectron2.data.common import DatasetFromList, MapDataset
from detectron2.data.dataset_mapper import DatasetMapper
from detectron2.data.detection_utils import check_metadata_consistency
from detectron2.data.samplers import InferenceSampler, RepeatFactorTrainingSampler, TrainingSampler
from detectron2.utils.logger import _log_api_usage

__all__ = [
    "build_detection_train_loader",
    "build_detection_test_loader",
    "get_detection_dataset_dicts",
]


def _get_known_category_id_map(cfg):
    raw_ids = list(getattr(cfg.OPDET.DATA, "KNOWN_CATEGORY_IDS", []))
    if not raw_ids:
        return None
    return {int(cid): idx for idx, cid in enumerate(raw_ids)}


def _is_train_name(name: str) -> bool:
    lname = name.lower()
    return "train" in lname


def _is_eval_name(name: str) -> bool:
    lname = name.lower()
    return ("test" in lname) or ("val" in lname) or ("valid" in lname)


def get_detection_dataset_dicts(names, filter_empty=True, min_keypoints=0, proposal_files=None, cfg=None):
    if isinstance(names, str):
        names = [names]
    assert len(names), names
    dataset_dicts = [DatasetCatalog.get(dataset_name) for dataset_name in names]
    for dataset_name, dicts in zip(names, dataset_dicts):
        assert len(dicts), "Dataset '{}' is empty!".format(dataset_name)

    if proposal_files is not None:
        assert len(names) == len(proposal_files)
        dataset_dicts = [
            load_proposals_into_dataset(dataset_i_dicts, proposal_file)
            for dataset_i_dicts, proposal_file in zip(dataset_dicts, proposal_files)
        ]

    dataset_dicts = list(itertools.chain.from_iterable(dataset_dicts))

    has_instances = "annotations" in dataset_dicts[0]
    if filter_empty and has_instances:
        dataset_dicts = filter_images_with_only_crowd_annotations(dataset_dicts)
    if min_keypoints > 0 and has_instances:
        dataset_dicts = filter_images_with_few_keypoints(dataset_dicts, min_keypoints)

    d_name = names[0]
    if _is_train_name(d_name):
        dataset_dicts = remove_unk_instances(cfg, dataset_dicts)
    elif _is_eval_name(d_name):
        dataset_dicts = label_known_class_and_unknown(cfg, dataset_dicts)

    if has_instances:
        try:
            class_names = MetadataCatalog.get(names[0]).thing_classes
            check_metadata_consistency("thing_classes", names)
            print_instances_class_histogram(dataset_dicts, class_names)
        except AttributeError:
            pass

    assert len(dataset_dicts), "No valid data found in {}.".format(",".join(names))
    return dataset_dicts


def remove_unk_instances(cfg, dataset_dicts):
    logger = logging.getLogger(__name__)
    known_id_map = _get_known_category_id_map(cfg)

    if known_id_map is None:
        num_known_classes = cfg.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES
        valid_classes = set(range(0, num_known_classes))
        logger.info("Valid classes: %s", sorted(valid_classes))
    else:
        valid_classes = set(known_id_map.keys())
        logger.info("Known category id remapping: %s", known_id_map)

    logger.info("Removing unknown objects from training set...")
    filtered = []
    for entry in copy.deepcopy(dataset_dicts):
        annos = []
        for annotation in entry.get("annotations", []):
            cid = int(annotation["category_id"])
            if cid in valid_classes:
                if known_id_map is not None:
                    annotation["category_id"] = known_id_map[cid]
                annos.append(annotation)
        if annos or not cfg.OPDET.DATA.REMOVE_IMAGES_WITHOUT_KNOWN:
            entry["annotations"] = annos
            filtered.append(entry)
    return filtered


def label_known_class_and_unknown(cfg, dataset_dicts):
    logger = logging.getLogger(__name__)
    known_id_map = _get_known_category_id_map(cfg)
    num_known_classes = cfg.MODEL.ROI_HEADS.NUM_KNOWN_CLASSES
    total_num_class = cfg.MODEL.ROI_HEADS.NUM_CLASSES
    unknown_class_id = total_num_class - 1

    if known_id_map is None:
        known_classes = set(range(0, num_known_classes))
        logger.info("Known classes: %s", sorted(known_classes))
    else:
        known_classes = set(known_id_map.keys())
        logger.info("Known category id remapping for eval: %s", known_id_map)

    logger.info("Labelling known instances and mapping unknown ones to class %s...", unknown_class_id)
    output = []
    for entry in copy.deepcopy(dataset_dicts):
        annos = entry.get("annotations", [])
        for annotation in annos:
            cid = int(annotation["category_id"])
            if cid in known_classes:
                if known_id_map is not None:
                    annotation["category_id"] = known_id_map[cid]
            else:
                annotation["category_id"] = unknown_class_id
        entry["annotations"] = annos
        output.append(entry)
    return output


def _train_loader_from_config(cfg, mapper=None, *, dataset=None, sampler=None):
    if dataset is None:
        dataset = get_detection_dataset_dicts(
            cfg.DATASETS.TRAIN,
            filter_empty=cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS,
            min_keypoints=cfg.MODEL.ROI_KEYPOINT_HEAD.MIN_KEYPOINTS_PER_IMAGE if cfg.MODEL.KEYPOINT_ON else 0,
            proposal_files=cfg.DATASETS.PROPOSAL_FILES_TRAIN if cfg.MODEL.LOAD_PROPOSALS else None,
            cfg=cfg,
        )
        _log_api_usage("dataset." + cfg.DATASETS.TRAIN[0])

    mapper = DatasetMapper(cfg, True) if mapper is None else mapper(cfg, True)

    if sampler is None:
        sampler_name = cfg.DATALOADER.SAMPLER_TRAIN
        logger = logging.getLogger(__name__)
        logger.info("Using training sampler %s", sampler_name)
        if sampler_name == "TrainingSampler":
            sampler = TrainingSampler(len(dataset))
        elif sampler_name == "RepeatFactorTrainingSampler":
            repeat_factors = RepeatFactorTrainingSampler.repeat_factors_from_category_frequency(
                dataset, cfg.DATALOADER.REPEAT_THRESHOLD
            )
            sampler = RepeatFactorTrainingSampler(repeat_factors)
        else:
            raise ValueError("Unknown training sampler: {}".format(sampler_name))

    return {
        "dataset": dataset,
        "sampler": sampler,
        "mapper": mapper,
        "total_batch_size": cfg.SOLVER.IMS_PER_BATCH,
        "aspect_ratio_grouping": cfg.DATALOADER.ASPECT_RATIO_GROUPING,
        "num_workers": cfg.DATALOADER.NUM_WORKERS,
    }


@configurable(from_config=_train_loader_from_config)
def build_detection_train_loader(
    dataset, *, mapper, sampler=None, total_batch_size=None, aspect_ratio_grouping=True, num_workers=0
):
    if isinstance(dataset, list):
        dataset = DatasetFromList(dataset, copy=False)
    if mapper is not None:
        dataset = MapDataset(dataset, mapper)
    if sampler is None:
        sampler = TrainingSampler(len(dataset))
    assert isinstance(sampler, torch.utils.data.sampler.Sampler)
    return build_batch_data_loader(
        dataset,
        sampler,
        total_batch_size,
        aspect_ratio_grouping=aspect_ratio_grouping,
        num_workers=num_workers,
    )


def _test_loader_from_config(cfg, dataset_name, mapper=None):
    if isinstance(dataset_name, str):
        dataset_name = [dataset_name]

    proposal_files = None
    if cfg.MODEL.LOAD_PROPOSALS:
        test_names = list(cfg.DATASETS.TEST)
        proposal_files = [cfg.DATASETS.PROPOSAL_FILES_TEST[test_names.index(name)] for name in dataset_name]

    dataset = get_detection_dataset_dicts(
        dataset_name,
        filter_empty=False,
        proposal_files=proposal_files,
        cfg=cfg,
    )
    mapper = DatasetMapper(cfg, False) if mapper is None else mapper(cfg, False)
    return {"dataset": dataset, "mapper": mapper, "num_workers": cfg.DATALOADER.NUM_WORKERS}


@configurable(from_config=_test_loader_from_config)
def build_detection_test_loader(dataset, *, mapper, sampler=None, num_workers=0):
    if isinstance(dataset, list):
        dataset = DatasetFromList(dataset, copy=False)
    if mapper is not None:
        dataset = MapDataset(dataset, mapper)
    if sampler is None:
        sampler = InferenceSampler(len(dataset))
    batch_sampler = torch.utils.data.sampler.BatchSampler(sampler, 1, drop_last=False)
    return torch.utils.data.DataLoader(
        dataset,
        num_workers=num_workers,
        batch_sampler=batch_sampler,
        collate_fn=trivial_batch_collator,
    )
