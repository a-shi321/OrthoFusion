# Preparation
## Install Pytorch

 Our code is conducted based on [faster-rcnn.pytorch](https://github.com/jwyang/faster-rcnn.pytorch),please setup the framework by it.

## Download dataset

The ClinicDB dataset could be download [Here](https://polyp.grand-challenge.org/CVCClinicDB/).

The Etis dataset could be download [Here](https://polyp.grand-challenge.org/EtisLarib/).

The ASEI dataset could be download [Here](https://endoscopy.selab.hcmus.edu.vn/).

The Inbreast dataset could be download [Here](https://www.kaggle.com/datasets/ganiesenov/inbreast).

The DDSM dataset could be download [Here](https://github.com/sposso/CBIS-DDSM-DATASET).


# Train and Test
1.train the model,you need to download the pretrained model [resnet_caffe](https://github.com/jwyang/faster-rcnn.pytorch） which is different with pure pytorch pretrained model

2.change the dataset root path in ./lib/model/utils/config.py and some dataset dir path in ./lib/datasets/xxx.py,the default data path is ./data

3 Train the model
# Train CLINICDB To ETIS-LARIB on Baseline DAF
CUDA_VISIBLE_DEVICES=GPU_ID python da_trainval_net_polyp.py --dataset CliDB2ETIS --net res101 --bs 1 --lr 1e-3 --lr_decay_step 6 --cuda

# Train CLINICDB To ETIS-LARIB on Our DAF+OF
CUDA_VISIBLE_DEVICES=GPU_ID python da_trainval_net_polyp_OF.py --dataset CliDB2ETIS --net res101 --bs 1 --lr 1e-3 --lr_decay_step 6 --cuda

# Test model in target domain 
CUDA_VISIBLE_DEVICES=GPU_ID python test_net.py --dataset CliDB2ETIS --part test_t --model_dir=# The path of your pth model --cuda
