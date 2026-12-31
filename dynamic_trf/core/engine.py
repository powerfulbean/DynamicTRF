import os
import logging
from typing import List, Any, Tuple, Union

import torch
import numpy as np

from tqdm import tqdm
from mtrf.model import TRF
from matplotlib import pyplot as plt

from tour.vis import plot_with_montage

from tour.torch_trainer import Context, SaveBest, BatchAccumulator, get_logger, pearsonr, close_logger_handlers

from .model import func_forward, from_pretrainedMixedRF
from ..utils import count_parameters, k_folds
from ..utils.io import checkFolder, pickle_save, pickle_load
from . import (
    data, NestedTensorList, NestedTensorDictList, Configuration,
    flatten_nested_list, ScalarTensor, DatasetTuple
)

from .model import (
    MixedTRF, 
    ASTRF, 
    CNNTRF, 
    build_mixed_model, 
    from_pretrainedMixedRF,
    PlotInterm,
)

from .mtrf_fitting import (
    combine_control_target_stims, mTRFAdaptor, mtrf_pearsonr
)

from . import protocol as dytrf_protocol

def split_data_for_subject(
    data:List[List[Any]], i_fold:int, n_folds:int) -> Tuple[List[List[Any]],List[List[Any]],List[List[Any]]]:
    train_data = []
    val_data = []
    test_data = []

    f_select_data = lambda x, idxs: [x[idx] for idx in idxs]
    for i_subj_data in data:
        n_trials = len(i_subj_data)
        k_folds_return = k_folds(i_fold, n_trials, n_folds)
        idx_train, idx_val, idx_test = k_folds_return
        train_data.append(
            f_select_data(i_subj_data, idx_train)
        )
        val_data.append(
            f_select_data(i_subj_data, idx_val)
        )
        test_data.append(
            f_select_data(i_subj_data, idx_test)
        )
    return train_data, val_data, test_data


def get_dim_info(train_data:Tuple[List[Any], List[Any], List[Any], List[Any]],):
    if len(train_data[0]) > 0:
        linInDim = train_data[0][0].shape[0]
    else:
        linInDim = 0
    nonlinInDim = train_data[1][0]['x'].shape[0]
    auxInDim = train_data[2][0]['x'].shape[0] - nonlinInDim
    outDim = train_data[3][0].shape[0]
    return dict(
        linInDim = linInDim,
        nonlinInDim = nonlinInDim,
        auxInDim = auxInDim,
        outDim = outDim,
    )


def plot_original_and_extended_trf(trf:TRF, extended_lag_trf:TRF, nonlinInDim:int):
    weights1 = trf.weights[-nonlinInDim:]
    weights2 = extended_lag_trf.weights[-nonlinInDim:]
    nInChan = weights1.shape[0]
    nOutChan =  weights1.shape[-1] 
    fig, axs = plt.subplots(
        2,
        sharex=True,                    # Link the x-axes
        gridspec_kw={"hspace": 0.2},    # Vertical gap, as a fraction of axes height
    )

    timelag1 = trf.times
    timelag2 = extended_lag_trf.times
    for j in range(nOutChan):
        for i in range(nInChan):
            t_w1 = weights1[i,:,j]
            t_w2 = weights2[i,:,j]
            axs[0].plot(timelag1, t_w1)
            # if j == 0:
            axs[1].plot(timelag2, t_w2)
    axs[0].set_title("normal time lag range TRF")
    axs[1].set_title("extended time lag range TRF")
    return fig


class TrainStep:

    def __call__(
        self,
        mixed_rf: MixedTRF,
        train_data:DatasetTuple,
        val_data:Union[DatasetTuple, None],
        configs: Configuration,
        folder:str,
    ) -> MixedTRF:
        checkFolder(folder)

        # oLog = None
        logger = get_logger(folder, if_print=False, name='dytrf/trainstep')
        logger.info(f"{mixed_rf}")
        logger.info(f'number of trainable parameters: {count_parameters(mixed_rf)}')#,True, oLog))
        logger.info('train step of dynamic trf start')

        metric_train_tag = 'train'
        metric_val_tag = 'val'

        trainerDir = folder
        srate = configs.fs
        device = configs.device
        batchSize = configs.batchSize
        optimStr = configs.optimizer
        minLr,maxLr = configs.lr
        wd1 = configs.wd
        lrScheduler = configs.lrScheduler

        model_configs = dict(
            configs = configs
        )
        dim_info = get_dim_info(train_data)
        model_configs.update(dim_info)

        train_torch_ds = data.TorchDataset(*train_data, device = device)
        stim_dict_tensor, resp = data.TorchDataset(*train_data, device = device)[0]
        train_torch_dl = torch.utils.data.DataLoader(train_torch_ds, batch_size=1)
        if val_data is not None:
            val_torch_ds = data.TorchDataset(*val_data, device=device)
            val_torch_dl = torch.utils.data.DataLoader(val_torch_ds, batch_size=1)

        assert batchSize == 1

        if dim_info['linInDim'] > 0:
            astrf:ASTRF = mixed_rf.trfs[1]
        else:
            astrf:ASTRF = mixed_rf.trfs[0]
        params_for_train = astrf.get_params_for_train()

        if optimStr == 'AdamW':
            optimizer = torch.optim.AdamW(
                params = params_for_train,
                lr = minLr,
                weight_decay = wd1
            )
        elif optimStr == 'AdamW-amsgrad':
            optimizer = torch.optim.AdamW(
                params = params_for_train,
                lr = minLr,
                weight_decay = wd1, amsgrad = True
            )
        elif optimStr == 'Adam':
            optimizer = torch.optim.Adam(
                params = params_for_train,
                lr = minLr,
                weight_decay = wd1, amsgrad = False
            )
        else:
            raise NotImplementedError()

        # oMixedRF.oNonLinTRF.stopUpdateLinear()
        astrf.stop_update_linear()
        cycleIter = (len(train_torch_ds) // batchSize) * 2
        if lrScheduler == 'cycle':
            lr_scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer,minLr,maxLr,cycleIter,mode = 'triangular2',cycle_momentum=False)
        elif lrScheduler is None:
            lr_scheduler = None
        elif lrScheduler == 'reduce':
            assert minLr == maxLr
            lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience = 4)
        else:
            raise NotImplementedError()
        
        f_mse = torch.nn.MSELoss()

        def func_metrics(batch, output:Tuple[torch.Tensor, torch.Tensor]):
            pred, y = output

            r = pearsonr(
                y.transpose(-1, -2),
                pred.transpose(-1, -2)
            )
            return {
                'loss': f_mse(y, pred),
                'r_avg': r.mean(),
                'r': r 
            }
        
        trainer_ctx = Context(
            mixed_rf,
            optimizer,
            func_metrics,
            trainerDir,
            if_print_metric=False,
        )

        if val_data is not None:
            target_metric = f'{metric_val_tag}/r_avg'
        else:
            target_metric = f'{metric_train_tag}/r_avg'
        save_best = SaveBest(trainer_ctx, target_metric, lambda old, new: old < new, tol = 20)

        epoch_start_from = 0
        if configs.checkpoint:
            if trainer_ctx.checkpoint_exists():
                trainer_ctx.load_checkpoint()
                if save_best.if_early_stop():
                    epoch_start_from = configs.epoch
                else:
                    epoch_start_from = trainer_ctx.state_current_epoch + 1

        func_plot = PlotInterm(srate, stim_dict_tensor, resp)
        progress_bar = tqdm(range(epoch_start_from, configs.epoch), desc = "training", leave = False, dynamic_ncols=True)

        for i_epoch in progress_bar:
            trainer_ctx.new_epochs()
            for batch in tqdm(train_torch_dl, desc = "batch", leave=False):
                optimizer.zero_grad()
                mixed_rf.train()
                output = func_forward(mixed_rf, batch)
                loss = f_mse(*output)
                loss.backward()
                optimizer.step()
                lr_scheduler.step()
            
            collab_metrics = {}

            _, train_metrics = trainer_ctx.evaluate_dataloader(
                metric_train_tag, 
                train_torch_dl,
                func_forward,
                save_in_context=True
            )
            collab_metrics.update(train_metrics)
            if val_data is not None:
                _, val_metrics = trainer_ctx.evaluate_dataloader(
                    metric_val_tag, 
                    val_torch_dl,
                    func_forward,
                    save_in_context=True
                )
                collab_metrics.update(val_metrics)
            
            progress_bar.set_postfix(collab_metrics)
            metrics_to_log = {k:trainer_ctx.metrics_log[k][-1] for k in trainer_ctx.metrics_log}
            # trainer_ctx.logger.info(f"epoch-{i_epoch}-{metrics_to_log}")
            ifUpdate, ifStop = save_best.step()
            
            if ifUpdate:
                fPlot:List[plt.Figure] = func_plot(mixed_rf)
                for i_fig, fig in enumerate(fPlot):
                    fig.savefig(f"{trainerDir}/{i_fig}.png")
                    plt.close(fig)
            
            if configs.checkpoint:
                trainer_ctx.save_checkpoint()
            
            if ifStop:
                break

        logger.info(f"train step of dynamic trf complete")

        saved_mixed_rf = from_pretrainedMixedRF(
            model_configs,
            save_best.target_path,
        )

        close_logger_handlers(logger)
        return saved_mixed_rf

class Trainer:

    def __init__(self, 
        train_step: dytrf_protocol.TrainStep = TrainStep(),
        mtrf_adaptor:dytrf_protocol.mTRFAdaptor = mTRFAdaptor(),
        cross_validation = True
    ):
        self.train_step = train_step
        self.mtrf_adaptor = mtrf_adaptor
        self.cross_validation = cross_validation

    def prepare_mixedtrf(
        self,
        trainerDir,
        trf:TRF,
        trf_lrg:TRF,
        train_data,
        configs: Configuration,
        seed = 42,
    ) -> MixedTRF:
        #get a sample test input for validating consistency between trf and nntrf
        torch.backends.cudnn.deterministic = True
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        dim_info = get_dim_info(train_data)
        nonlinInDim = dim_info['nonlinInDim']
        linInDim = dim_info['linInDim']

        if trf is not None:
            linW = trf.weights
            linB = trf.bias
        else:
            linW = None
            linB = None
        linW_lrgrLag = trf_lrg.weights

        mixed_rf:MixedTRF = build_mixed_model(**dim_info, configs=configs)
        #additionaly we also fit a linear TRF with larger time lag for non-linear shifting of TRF
        
        if linInDim > 0:
            cnntrf:CNNTRF = mixed_rf.trfs[0]
            cnntrf.loadFromMTRFpy(linW[0:linInDim], linB/2, configs.device)
            astrf:ASTRF = mixed_rf.trfs[1]
        else:
            astrf:ASTRF = mixed_rf.trfs[0]
        astrf.trfsGen.fitFuncTRF(linW_lrgrLag[-nonlinInDim:])
        if linInDim > 0:
            b_to_set = linB/2
        else:
            b_to_set = linB
        if linW is not None:
            astrf.set_linear_weights(linW[-nonlinInDim:], b_to_set)
        astrf.if_enable_trfsGen = False
        astrf.stop_update_linear()

        """
        plot original trf and extended trf
        """
        fig = plot_original_and_extended_trf(trf, trf_lrg, nonlinInDim)
        fig.savefig(f'{trainerDir}/vis_trf_extendedtrf.png')
        plt.close(fig)
        fig = astrf.trfsGen.basisTRF.vis(fs=configs.fs)
        fig.savefig(f'{trainerDir}/visFTRF.png')
        plt.close(fig)
        
        #validate the results are almost the same
        dldr = torch.utils.data.DataLoader(data.TorchDataset(*train_data,device = configs.device),batch_size = 1)
        nnTRFInput = next(iter(dldr))
        mtrf_stim, mtrf_resp = combine_control_target_stims(
            [train_data[i] for i in [0,1,3]], 
            configs.fs,
        )
        
        mtrf_stim = mtrf_stim[0].T
        mtrf_resp = mtrf_resp[0].T
                
        real_feats_keys = mixed_rf.feats_keys
        if linInDim > 0:
            mixed_rf.feats_keys = [[data.CONTROL_STIM_TAG], [data.TARGET_STIM_TAG]]
        else:
            mixed_rf.feats_keys = [[data.TARGET_STIM_TAG]]

        mtrf_output = trf.predict([mtrf_stim], [mtrf_resp])
        mtrf_resp = mtrf_resp.cpu().numpy()
        mtrf_pred = mtrf_output[0][0].cpu().numpy()
        mtrf_r = mtrf_output[1].cpu().numpy()[0]

        dytrf_output = mixed_rf(*nnTRFInput)
        dytrf_pred = dytrf_output[0].detach().cpu()[0].T
        dytrf_croped_resp = dytrf_output[1].detach().cpu()[0].T
        dytrf_r = pearsonr(dytrf_pred, dytrf_croped_resp).numpy()
        dytrf_pred = dytrf_pred.numpy()
        dytrf_croped_resp = dytrf_croped_resp.numpy()

        assert np.allclose(mtrf_resp, dytrf_croped_resp)
        # print("passed mtrf and dytrf real resp check")

        try:
            assert np.allclose(dytrf_pred,mtrf_pred)
        except:
            print(   
                dytrf_pred.shape, mtrf_pred.shape,
            )
            print(np.abs(dytrf_pred - mtrf_pred).max(),
                np.abs(dytrf_pred - mtrf_pred).argmax(),)
            raise

        # mtrf_r2 = mtrf_pearsonr(mtrf_pred, mtrf_resp)
        # dytrf_r2 = mtrf_pearsonr(dytrf_pred, dytrf_croped_resp)
        try:
            assert np.allclose(dytrf_r, mtrf_r)
        except:
            print(dytrf_r.shape, mtrf_r.shape)
            # print(dytrf_r, mtrf_r, mtrf_r2, dytrf_r2)
            raise 
        print("passed mtrf and dytrf prediction test", dytrf_r, mtrf_r)

        # mtrf_train_rs = self.mtrf_adaptor.test_mtrf_model(trf, [[d_] for d_ in train_data], configs)
        # lintrf_train_rs = test_model(mixed_rf, [[d_] for d_ in train_data], configs, trainerDir)
        # bad = ((lintrf_train_rs - mtrf_train_rs).abs() > 1e-6).any(-1)[0]
        # cropped = torch.tensor([
        #     bool(torch.ceil(t['timeinfo'][0, -1] * configs.fs) + astrf.nWin < y.shape[-1])
        #     for t, y in zip(train_data[1], train_data[3])
        # ])
        # # mismatched, cropped, mismatched but not explained by cropping
        # print(bad.sum().item(), cropped.sum().item(), (bad & ~cropped).sum().item())
        # torch.testing.assert_close(lintrf_train_rs, mtrf_train_rs)


        #enable non-linear
        mixed_rf.feats_keys = real_feats_keys
        astrf.if_enable_trfsGen = True

        astrf.stop_update_linear()
        astrf.trfsGen.basisTRF.disable_grad_weights()
        return mixed_rf


    def _run(
        self,
        train_data: DatasetTuple,
        val_data: Union[DatasetTuple, None],
        test_data: DatasetTuple,
        configs:Configuration,
        t_tar_dir: str,
        t_mtrf_file: str,
        logger:logging.Logger,
    ):
        # the function that do a single run pass given the training dataset
        train_data_flattened = [flatten_nested_list(d) for d in train_data]
        if os.path.exists(t_mtrf_file):
            t_trf, t_trf_lrg, t_wd, t_mean_r, t_r = pickle_load(t_mtrf_file)
            if val_data is not None:
                val_data_flattened = [flatten_nested_list(d) for d in val_data]
            else:
                val_data_flattened = None
        else:
            if val_data is None:
                t_trf, t_trf_lrg, t_wd, t_mean_r, t_r = self.mtrf_adaptor.trf_with_best_reg_innerCV(
                    train_data=train_data_flattened, configs=configs)
                val_data_flattened = None
            else:
                val_data_flattened = [flatten_nested_list(d) for d in val_data]
                t_trf, t_trf_lrg, t_wd, t_mean_r, t_r = self.mtrf_adaptor.trf_with_best_reg(
                    train_data=train_data_flattened, val_data=val_data_flattened, configs=configs)
            pickle_save(
                (t_trf, t_trf_lrg, t_wd, t_mean_r, t_r),
                t_mtrf_file
            )

        logger.info(f"selected lambda is: {t_wd}, the best validation metric is: {t_mean_r}")
        if val_data is not None:
            t_val_r = self.mtrf_adaptor.test_mtrf_model(t_trf, val_data, configs).mean().item()
            logger.info(f"the best validation r is: {t_val_r}")

        mtrf_test_rs = self.mtrf_adaptor.test_mtrf_model(t_trf, test_data, configs)
        logger.info(f"mtrf test r: {mtrf_test_rs.shape}, {mtrf_test_rs.mean()}")
        mtrf_train_rs = self.mtrf_adaptor.test_mtrf_model(t_trf, train_data, configs)
        logger.info(f"mtrf train r: {mtrf_train_rs.shape}, {mtrf_train_rs.mean()}")

        # mtrf_train_rs2 = self.mtrf_adaptor.test_mtrf_model_flatten_input(t_trf, train_data_flattened, configs)
        # logger.info(f"mtrf train r2: {mtrf_train_rs2.shape}, {mtrf_train_rs2.mean()}")
        # assert np.allclose(mtrf_train_rs, mtrf_train_rs2)
        if not configs.mtrf_only:
            mixed_rf = self.prepare_mixedtrf(t_tar_dir, t_trf, t_trf_lrg, train_data_flattened, configs, configs.randomSeed)
            mixed_rf = self.train_step(mixed_rf, train_data_flattened, val_data_flattened, configs, t_tar_dir)
            dytrf_test_rs = test_model(mixed_rf, test_data, configs, t_tar_dir)
            logger.info(f"dytrf test r: {dytrf_test_rs.shape}, {dytrf_test_rs.mean()}")
            dytrf_train_rs = test_model(mixed_rf, train_data, configs, t_tar_dir)
            logger.info(f"dytrf train r: {dytrf_train_rs.shape}, {dytrf_train_rs.mean()}")
            astrf:ASTRF = mixed_rf.trfs[1]
            astrf.if_enable_trfsGen = False
            lintrf_train_rs = test_model(mixed_rf, train_data, configs, t_tar_dir)
            astrf.if_enable_trfsGen =  True
            # print(lintrf_train_rs[0, :10], mtrf_train_rs[0, :10])
            torch.testing.assert_close(lintrf_train_rs, mtrf_train_rs)
            logger.info(f"dytrf linear mode train r: {lintrf_train_rs.shape}, {lintrf_train_rs.mean()}")
        else:
            dytrf_test_rs = None
        return mtrf_test_rs, dytrf_test_rs, mixed_rf

    def run(
        self,
        train_data:DatasetTuple,
        val_data:Union[DatasetTuple, None],
        test_data:DatasetTuple,
        configs:Configuration,
        montage = None,
    ):
        saved_mtrf_filename = "saved_mtrf.pkl"
        test_result_filename = "testr.pt"
        logger = get_logger(configs.tarDir, if_print=True, name='dytrf')
        logger.info('dynamic trf analysis started')
        n_folds = configs.nFolds
        t_tar_dir = f'{configs.tarDir}'
        checkFolder(t_tar_dir)
        t_mtrf_file = f"{t_tar_dir}/{saved_mtrf_filename}"
        mtrf_rs, dytrf_rs, mixed_rf = self._run(
            train_data=train_data,
            val_data=val_data,
            test_data=test_data,
            configs=configs,
            t_tar_dir=t_tar_dir,
            t_mtrf_file=t_mtrf_file,
            logger=logger
        )
        if dytrf_rs is not None:
            if montage is not None:
                plot_with_montage(montage, (dytrf_rs - mtrf_rs).mean((0,1)), 'r-imprv', None, t_tar_dir)

        torch.save(
            {
                'mtrf_r': mtrf_rs,
                'dytrf_r': dytrf_rs,
            },
            f"{configs.tarDir}/{test_result_filename}",
        )
        logger.info('dynamic trf analysis completed')
        close_logger_handlers(logger)
        return mixed_rf

    def run_cv(
        self,
        control_stims:NestedTensorList, 
        target_stims:NestedTensorDictList, 
        modulation_stims:NestedTensorDictList,
        resps:NestedTensorList, 
        configs:Configuration,
        montage = None,
    ):
        """
        Parameters:
        ------------
        control_stims: NestedTensorList
            the timeseries of control stimuli,
            nested List of tensor each item of the outer list corresponding to one subject, each item of the inner list corresponding to one trial
            the size of it is [# of subject * [# of trials * (n_samples, n_channels)]]
        target_stims: NestedTensorDictList
            the dict of target stimuli
            nested List of tensor each item of the outer list corresponding to one subject, each item of the inner list corresponding to one trial
            the size of it is [# of subject * [# of trials * StimDict]]
        resps: NestedTensorList
            the brain responses
        configs: dict
            configuration parameters of dynamic trf
        """
        saved_mtrf_filename = "saved_mtrf.pkl"
        test_result_filename = "testr.pt"
        logger = get_logger(configs.tarDir, if_print=True, name='dytrf')
        logger.info('dynamic trf analysis started (CV)')
        n_folds = configs.nFolds
        mtrf_rs = []
        dytrf_rs = []
        for i_fold in tqdm(range(n_folds), desc='cross validation', leave=False):
            t_tar_dir = f'{configs.tarDir}/{i_fold}'
            checkFolder(t_tar_dir)
            t_mtrf_file = f"{t_tar_dir}/{saved_mtrf_filename}"
            logger.info(f"start the {i_fold}th fold")
            control_stims_splited= split_data_for_subject(
                control_stims,
                i_fold,
                n_folds
            )
            target_stims_splited= split_data_for_subject(
                target_stims,
                i_fold,
                n_folds
            )
            modulation_stims_splited = split_data_for_subject(
                modulation_stims,
                i_fold,
                n_folds
            )
            resps_splited= split_data_for_subject(
                resps,
                i_fold,
                n_folds
            )
            
            train_data, val_data, test_data = list(zip(
                control_stims_splited,
                target_stims_splited,
                modulation_stims_splited,
                resps_splited,
            ))

            mtrf_test_rs, dytrf_test_rs, _ = self._run(
                train_data=train_data,
                val_data=val_data,
                test_data=test_data,
                configs=configs,
                t_tar_dir=t_tar_dir,
                t_mtrf_file=t_mtrf_file,
                logger=logger
            )
            mtrf_rs.append(mtrf_test_rs)
            if dytrf_test_rs is not None:
                dytrf_rs.append(dytrf_test_rs)
                if montage is not None:
                    plot_with_montage(montage, (dytrf_test_rs - mtrf_test_rs).mean((0,1)), 'r-imprv', None, t_tar_dir)

        mtrf_rs = torch.cat(mtrf_rs,1)
        if len(dytrf_rs) > 0:
            dytrf_rs = torch.cat(dytrf_rs,1)
        torch.save(
            {
                'mtrf_r': mtrf_rs,
                'dytrf_r': dytrf_rs,
            },
            f"{configs.tarDir}/{test_result_filename}",
        )
        logger.info('dynamic trf analysis completed')
        close_logger_handlers(logger)
            

def test_model(
    mixed_rf: MixedTRF,
    test_data: Tuple[List[List[Any]], List[List[Any]], List[List[Any]], List[List[Any]]],
    configs: Configuration,
    folder:str,
):
    test_data = list(test_data)
    if len(test_data[0]) == 0:
        test_data[0] = [[] for _ in test_data[1]]

    trainerDir = folder
    device = configs.device

    f_mse = torch.nn.MSELoss()
    def func_metrics(batch, output:Tuple[torch.Tensor, torch.Tensor]):
        pred, y = output

        r = pearsonr(
            y.transpose(-1, -2),
            pred.transpose(-1, -2)
        )
        return {
            'loss': f_mse(y, pred),
            'r_avg': r.mean(),
            'r': r 
        }

    trainer_ctx = Context(
        mixed_rf,
        None,
        func_metrics,
        trainerDir,
        if_print_metric=False
    )

    # (n_subjs, n_trials_this_fold, n_resp_chans)
    rs = torch.zeros(
        (len(test_data[-1]), len(test_data[-1][0]), test_data[-1][0][0].shape[0]), 
        dtype=test_data[-1][0][0].dtype
    )

    def func_cat(values):
        # print(torch.cat(values).shape)
        if values[0].ndim == 0:
            return torch.stack(values)
        else:
            return torch.cat(values)

    for i_subj, t_test_data in enumerate(zip(*test_data)):
        test_torch_ds = data.TorchDataset(*t_test_data, device=device)
        test_torch_dl = torch.utils.data.DataLoader(test_torch_ds, batch_size=1)
        metrics, _ = trainer_ctx.evaluate_dataloader(
            'test', test_torch_dl, func_forward, f_reduce_metrics_records=func_cat
        )
        metrics = metrics['test/r']
        # print(metrics.shape)
        rs[i_subj] = metrics
    return rs

