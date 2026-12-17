"""固定患者清单的数据调用；正式测试与CQ500机制清单分别传入。"""
from src.dataset import CTVolume


def iter_volumes(manifest, dataset):
    """逐患者打开CTVolume并及时关闭，保留真实相邻层及统一x/r语义。"""
    for source in manifest[dataset]["sources"]:
        options = {k: v for k, v in source.items() if k not in {"patients", "realization"}}
        for patient in source["patients"]:
            with CTVolume(patient=patient, **options) as volume:
                yield volume, source.get("realization", 1)
