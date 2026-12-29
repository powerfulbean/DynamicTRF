
from typing import List, Any, Annotated, Tuple, TypedDict, NamedTuple, Union, Sequence
# from typing_extensions  import TypedDict as OldTypedDict, TypeVar as OldTypeVar

from dataclasses import dataclass
from itertools import chain

import torch
import numpy as np

from ..utils.io import checkFolder


LambdaRange = Union[Tuple[float, float], Tuple[float, float, int]]

"""
{
    'x': discrete_values,
    'timeinfo': [2, same_length_of_x] 2: wordonset and wordoffset
}
"""

def lambda_grid(power_range: Sequence[float]) -> np.ndarray:
    """0 followed by np.logspace over the given log10 range.

    power_range: (low, high) or (low, high, n_steps)
        low, high : log10 of the smallest and largest non-zero lambda
        n_steps   : number of log-spaced values; default one per power of 10
                    (round(high - low) + 1), e.g. (-4, 4) -> 1e-4, 1e-3, ..., 1e4
    """
    if len(power_range) not in (2, 3):
        raise ValueError(f"lambda_range_power needs 2 or 3 values, got {tuple(power_range)}")
    low, high = float(power_range[0]), float(power_range[1])
    if high < low:
        raise ValueError(f"lambda_range_power: high ({high}) is below low ({low})")

    if len(power_range) == 3:
        n = power_range[2]
        if float(n) != int(n) or int(n) < 1:
            raise ValueError(f"lambda_range_power: n_steps must be a positive whole number, got {n}")
        n = int(n)
    else:
        n = int(round(high - low)) + 1

    return np.hstack((1e-8, np.logspace(low, high, n)))

class StimDictTensor(TypedDict):
    x: torch.Tensor
    timeinfo: torch.Tensor
    tag: List[str]
    aux_tags: Any

@dataclass
class Configuration:
    folderName: str = 'dynamic_trf'
    workspace: str = './'
    mtrf_only: bool = False
    contextModel: str = 'CausalConv'
    nContextWin: int = 2
    fTRFMode: str = '+-a,b'
    nBasis: int = 21
    timelag: Tuple[int, int] = (0, 700)
    nFolds: int = 10
    epoch: int = 100
    batchSize: int = 1
    wd: float = 0.01
    lr: Tuple[float, float]= (0.001,0.001)
    optimizer: str = 'AdamW'
    lrScheduler: str = 'cycle'
    randomSeed: int = 42
    fs: int = -1
    extraTimeLag: int = 200
    device:str = 'cpu'
    checkpoint:bool = False
    lambda_range_power: LambdaRange = (-4, 4)
    basis_trf_name:str = 'gauss'

    @property
    def tarDir(self):
        out = self.workspace + '/' + self.folderName
        checkFolder(out)
        return out
    
    @property
    def limitOfShift_idx(self):
        return int(np.ceil(self.fs * self.extraTimeLag/1000))

    def __post_init__(self):
        lambda_grid(self.lambda_range_power) 

    @property
    def lambdas(self) -> np.ndarray:
        """Regularization values to search: 0, then log-spaced over lambda_range_power."""
        return lambda_grid(self.lambda_range_power)


ScalarTensor = Annotated[torch.Tensor, "scalar (shape=())"]

# StimDictArray = StimDict[np.ndarray]
# StimDictTensor = StimDict[torch.Tensor]


NestedArrayList = List[List[np.ndarray]]
# NestedArrayDictList = List[List[StimDictArray]]

TensorList = List[torch.Tensor]
DictTensorList = List[StimDictTensor]
NestedTensorList = List[List[torch.Tensor]]
NestedTensorDictList = List[List[StimDictTensor]]
DatasetTuple = Tuple[NestedTensorList, NestedTensorDictList, NestedTensorDictList, NestedTensorList]

@dataclass(frozen=True)
class DynamicTRFInput:
    control_stims:NestedTensorList
    target_stims:NestedTensorDictList
    modulation_stims:NestedTensorDictList
    resps:NestedTensorList

DatasetTuple = NamedTuple(
    'DatasetTuple',
    [
        ('control_stims', NestedTensorList),
        ('target_stims', NestedTensorDictList),
        ('modulation_stims', NestedTensorDictList),
        ('resps', NestedTensorList)
    ]
)

def flatten_nested_list(data: List[List[Any]]) -> List[Any]:
    return list(chain.from_iterable(data))
