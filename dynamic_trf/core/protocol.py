
from typing import List, Any, Tuple, Protocol, Union

import torch

from . import (
    NestedTensorList, NestedTensorDictList, Configuration, DatasetTuple, ScalarTensor
)
from .model import (
    MixedTRF, 
)
from mtrf.model import TRF

class PlotInterm(Protocol):
    
    def __call__(
        self,
        mixed_rf: MixedTRF,
        train_data:Tuple[List[Any], List[Any], List[Any], List[Any]],
        val_data:Tuple[List[Any], List[Any], List[Any], List[Any]],
        configs: Configuration,
        folder:str,
    ) -> MixedTRF:
        return MixedTRF('cpu', None, None)

class TrainStep(Protocol):

    
    def __call__(
        self,
        mixed_rf: MixedTRF,
        train_data:DatasetTuple,
        val_data:Union[DatasetTuple, None],
        configs: Configuration,
        folder:str,
    ) -> MixedTRF:
        return MixedTRF('cpu', None, None)


class Trainer(Protocol):

    train_step: TrainStep

    def __init__(
        self,
        train_step:TrainStep,
    ):
        pass

    def prepare_mixedtrf(
            self,
            trainerDir,
            trf:TRF,
            trf_lrg:TRF,
            train_data,
            configs: Configuration,
            seed = 42,
        ) -> MixedTRF:
        return MixedTRF(None, None, None)

    def run(
        self,
        control_stims:NestedTensorList, 
        target_stims:NestedTensorDictList, 
        modulation_stims:NestedTensorDictList,
        resps:NestedTensorList, 
        configs:Configuration,
        montage = None,
    ):
        pass

class mTRFAdaptor(Protocol):

    def trf_with_best_reg(self,
        train_data:Tuple[List[Any], List[Any], List[Any], List[Any]],
        val_data:Tuple[List[Any], List[Any], List[Any], List[Any]],
        configs: Configuration,
    )->Tuple[TRF, TRF, ScalarTensor, ScalarTensor, torch.Tensor]:
        return

    def trf_with_best_reg_innerCV(self,
        train_data:Tuple[List[Any], List[Any], List[Any], List[Any]],
        configs: Configuration,
    )->Tuple[TRF, TRF, ScalarTensor, ScalarTensor, torch.Tensor]:
        return

    def test_mtrf_model(
        self,
        trf: TRF,
        test_data: Tuple[List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]]],
        configs: Configuration,
    )->torch.Tensor:
        return 


    def test_mtrf_model_flatten_input():
        pass




    