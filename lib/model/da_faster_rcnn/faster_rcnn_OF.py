import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import torchvision.models as models
from torch.autograd import Variable
import numpy as np
from model.utils.config import cfg
from model.rpn.rpn import _RPN
import torch.optim as optim
from model.roi_layers import ROIAlign, ROIPool

# from model.roi_pooling.modules.roi_pool import _RoIPooling
# from model.roi_align.modules.roi_align import RoIAlignAvg

from model.rpn.proposal_target_layer_cascade import _ProposalTargetLayer
import time
import pdb
from model.utils.net_utils import _smooth_l1_loss, _crop_pool_layer, _affine_grid_gen, _affine_theta
from model.da_faster_rcnn.DA import _ImageDA
from model.da_faster_rcnn.DA import _InstanceDA
class _fasterRCNN(nn.Module):
    """ faster RCNN """
    def __init__(self, classes, class_agnostic):
        super(_fasterRCNN, self).__init__()
        self.classes = classes
        self.n_classes = len(classes)
        self.class_agnostic = class_agnostic
        # loss
        self.RCNN_loss_cls = 0
        self.RCNN_loss_bbox = 0

        # define rpn
        self.RCNN_rpn = _RPN(self.dout_base_model)
        self.RCNN_proposal_target = _ProposalTargetLayer(self.n_classes)

        # self.RCNN_roi_pool = _RoIPooling(cfg.POOLING_SIZE, cfg.POOLING_SIZE, 1.0/16.0)
        # self.RCNN_roi_align = RoIAlignAvg(cfg.POOLING_SIZE, cfg.POOLING_SIZE, 1.0/16.0)

        self.RCNN_roi_pool = ROIPool((cfg.POOLING_SIZE, cfg.POOLING_SIZE), 1.0/16.0)
        self.RCNN_roi_align = ROIAlign((cfg.POOLING_SIZE, cfg.POOLING_SIZE), 1.0/16.0, 0)

        self.RCNN_imageDA = _ImageDA(self.dout_base_model)
        self.RCNN_instanceDA = _InstanceDA(self.dout_ins_model)
        self.consistency_loss = torch.nn.MSELoss(size_average=False)
    def forward(self, im_data, im_info, gt_boxes, num_boxes,
                tgt_im_data, tgt_im_info, tgt_gt_boxes, tgt_num_boxes,lr):
        need_backprop = torch.tensor([0.0]).cuda()
        tgt_need_backprop = torch.tensor([1.0]).cuda()

        self.opt_g = optim.SGD(filter(lambda p: p.requires_grad, self.RCNN_base.parameters()), lr=lr)


        # print("这里是正常的daf中的faster rcnn结构，瞅瞅")
        batch_size = im_data.size(0)
        im_info = im_info.data  # (size1,size2, image ratio(new image / source image) )
        gt_boxes = gt_boxes.data
        num_boxes = num_boxes.data
        need_backprop = need_backprop.data

        # feed image data to base model to obtain base feature map
        base_feat = self.RCNN_base(im_data)  # 在vgg16.py里面获取feature map

        # feed base feature map tp RPN to obtain rois
        self.RCNN_rpn.train()  ######################################原版faster rcnn没有####################这一步啥意思######################################3
        rois, rpn_loss_cls, rpn_loss_bbox = self.RCNN_rpn(base_feat, im_info, gt_boxes, num_boxes)

        # if it is training phrase, then use ground trubut bboxes for refining
        if self.training:
            roi_data = self.RCNN_proposal_target(rois, gt_boxes, num_boxes)
            rois, rois_label, rois_target, rois_inside_ws, rois_outside_ws = roi_data

            rois_label = Variable(rois_label.view(-1).long())
            rois_target = Variable(rois_target.view(-1, rois_target.size(2)))
            rois_inside_ws = Variable(rois_inside_ws.view(-1, rois_inside_ws.size(2)))
            rois_outside_ws = Variable(rois_outside_ws.view(-1, rois_outside_ws.size(2)))
        else:
            rois_label = None
            rois_target = None
            rois_inside_ws = None
            rois_outside_ws = None
            rpn_loss_cls = 0
            rpn_loss_bbox = 0

        rois = Variable(rois)
        # do roi pooling based on predicted rois

        if cfg.POOLING_MODE == 'align':
            pooled_feat = self.RCNN_roi_align(base_feat, rois.view(-1, 5))
        elif cfg.POOLING_MODE == 'pool':
            pooled_feat = self.RCNN_roi_pool(base_feat, rois.view(-1, 5))

        # feed pooled features to top model
        pooled_feat = self._head_to_tail(pooled_feat)

        # compute bbox offset
        bbox_pred = self.RCNN_bbox_pred(pooled_feat)
        if self.training and not self.class_agnostic:
            # select the corresponding columns according to roi labels
            bbox_pred_view = bbox_pred.view(bbox_pred.size(0), int(bbox_pred.size(1) / 4), 4)
            bbox_pred_select = torch.gather(bbox_pred_view, 1, rois_label.view(rois_label.size(0), 1, 1).expand(rois_label.size(0), 1, 4))
            bbox_pred = bbox_pred_select.squeeze(1)

        # compute object classification probability
        cls_score = self.RCNN_cls_score(pooled_feat)
        cls_prob = F.softmax(cls_score, 1)

        RCNN_loss_cls = 0
        RCNN_loss_bbox = 0

        if self.training:
            # classification loss

            # print("labels range:", rois_label.min().item(), rois_label.max().item())
            # print("label:",rois_label)
            RCNN_loss_cls = F.cross_entropy(cls_score, rois_label)

            # bounding box regression L1 loss
            # print("这是个什么玩意1", bbox_pred)
            # print("这是个什么玩意2", rois_target)
            RCNN_loss_bbox = _smooth_l1_loss(bbox_pred, rois_target, rois_inside_ws, rois_outside_ws)

        cls_prob = cls_prob.view(batch_size, rois.size(1), -1)
        bbox_pred = bbox_pred.view(batch_size, rois.size(1), -1)

        """ =================== for target =========================="""

        tgt_batch_size = tgt_im_data.size(0)
        tgt_im_info = tgt_im_info.data  # (size1,size2, image ratio(new image / source image) )
        tgt_gt_boxes = tgt_gt_boxes.data
        tgt_num_boxes = tgt_num_boxes.data
        tgt_need_backprop = tgt_need_backprop.data

        # feed image data to base model to obtain base feature map
        tgt_base_feat = self.RCNN_base(tgt_im_data)

        # feed base feature map tp RPN to obtain rois
        self.RCNN_rpn.eval()  #######################################原版faster rcnn没有####################这一步啥意思######################################3
        tgt_rois, tgt_rpn_loss_cls, tgt_rpn_loss_bbox = \
            self.RCNN_rpn(tgt_base_feat, tgt_im_info, tgt_gt_boxes, tgt_num_boxes)

        # if it is training phrase, then use ground trubut bboxes for refining

        tgt_rois_label = None
        tgt_rois_target = None
        tgt_rois_inside_ws = None
        tgt_rois_outside_ws = None
        tgt_rpn_loss_cls = 0
        tgt_rpn_loss_bbox = 0

        tgt_rois = Variable(tgt_rois)
        # do roi pooling based on predicted rois

        if cfg.POOLING_MODE == 'align':
            tgt_pooled_feat = self.RCNN_roi_align(tgt_base_feat, tgt_rois.view(-1, 5))
        elif cfg.POOLING_MODE == 'pool':
            tgt_pooled_feat = self.RCNN_roi_pool(tgt_base_feat, tgt_rois.view(-1, 5))

        # feed pooled features to top model
        tgt_pooled_feat = self._head_to_tail(tgt_pooled_feat)

        """  DA loss    """

        # DA LOSS
        DA_img_loss_cls = 0
        DA_ins_loss_cls = 0

        tgt_DA_img_loss_cls = 0
        tgt_DA_ins_loss_cls = 0

        base_score = self.RCNN_imageDA(base_feat, need_backprop)
        base_label=torch.zeros_like(base_score[:, 0, :, :],dtype=torch.long).cuda()


        # Image DA
        base_prob = F.log_softmax(base_score, dim=1)
        DA_img_loss_cls = F.nll_loss(base_prob, base_label)

        instance_sigmoid= self.RCNN_instanceDA(pooled_feat, need_backprop)
        same_size_label=torch.zeros(instance_sigmoid.size(0),1,dtype=torch.float, device=instance_sigmoid.device)

        try:
            instance_loss = nn.BCELoss()
        except Exception as e:
            print("Error:", e)
            print("Output:", output)
            print("Labels:", labels)
            raise


        #instance_loss = nn.BCELoss()
        #instance_loss=nn.BCEWithLogitsLoss()
        DA_ins_loss_cls = instance_loss(instance_sigmoid, same_size_label)

        # consistency_prob = torch.max(F.softmax(base_score, dim=1),dim=1)[0]
        consistency_prob = F.softmax(base_score, dim=1)[:, 1, :, :]
        consistency_prob = torch.mean(consistency_prob)
        consistency_prob = consistency_prob.repeat(instance_sigmoid.size())

        DA_cst_loss = self.consistency_loss(instance_sigmoid, consistency_prob.detach())

        """  ************** taget loss ****************  """

        tgt_base_score =self.RCNN_imageDA(tgt_base_feat, tgt_need_backprop)
        tgt_base_label=torch.ones_like(tgt_base_score[:, 0, :, :], dtype=torch.long).cuda()
        # Image DA
        tgt_base_prob = F.log_softmax(tgt_base_score, dim=1)
        tgt_DA_img_loss_cls = F.nll_loss(tgt_base_prob, tgt_base_label)

        tgt_instance_sigmoid= self.RCNN_instanceDA(tgt_pooled_feat, tgt_need_backprop)
        tgt_same_size_label= torch.ones(tgt_instance_sigmoid.size(0), 1,dtype=torch.float, device=tgt_instance_sigmoid.device)
        # tgt_instance_loss = nn.BCELoss()
        try:
            tgt_instance_loss = nn.BCELoss()
        except Exception as e:
            print("t_Error:", e)
            print("t_Output:", output)
            print("t_Labels:", labels)
            raise

        #tgt_instance_loss=nn.BCEWithLogitsLoss()
        tgt_DA_ins_loss_cls =tgt_instance_loss(tgt_instance_sigmoid, tgt_same_size_label)

        tgt_consistency_prob = F.softmax(tgt_base_score, dim=1)[:, 0, :, :]
        tgt_consistency_prob = torch.mean(tgt_consistency_prob)
        tgt_consistency_prob = tgt_consistency_prob.repeat(tgt_instance_sigmoid.size())

        tgt_DA_cst_loss = self.consistency_loss(tgt_instance_sigmoid, tgt_consistency_prob.detach())


        # print("kaishijisuan =====CAGrad")
        loss_det = RCNN_loss_cls.mean()
        loss_reg = RCNN_loss_bbox.mean()
        loss_da = DA_ins_loss_cls.mean() + tgt_DA_ins_loss_cls.mean()+tgt_DA_img_loss_cls.mean()+DA_img_loss_cls.mean()

        loss_det.backward(retain_graph=True)
        g1 = self.getgrad(self.RCNN_base)
        self.opt_g.zero_grad()

        loss_da.backward(retain_graph=True)
        g2 = self.getgrad(self.RCNN_base)
        self.opt_g.zero_grad()

        loss_reg.backward(retain_graph=True)
        g3 = self.getgrad(self.RCNN_base)
        self.opt_g.zero_grad()

        eps = 1e-10

        # === 原始余弦值 ===
        def cosine_similarity(v1, v2):
            return torch.dot(v1, v2) / (v1.norm() * v2.norm() + eps)

        cos_g1g2 = cosine_similarity(g1, g2)
        cos_g1g3 = cosine_similarity(g1, g3)
        cos_g2g3 = cosine_similarity(g2, g3)

        original_cos_str = f"{cos_g1g2.item():.6f}  {cos_g1g3.item():.6f}  {cos_g2g3.item():.6f}"
        # print("======")
        # print(f"[原始余弦值]\n{original_cos_str}\n")
        with open('original_cos.txt', 'a') as f:
            f.write(original_cos_str + "\n")

        # === 调和函数（剔除负向投影） ===
        def harmonize_gradient(gi, gj_list):
            tau = 1.0
            gi_mod = gi.clone()
            for gj in gj_list:
                dot = torch.dot(gj, gi)
                if dot < 0:
                    proj = (dot / (gj.norm() ** 2 + eps)) * gj
                    gi_mod -= proj
                    tau -= dot / (gi.norm() ** 2 + eps)
            return gi_mod, tau

        # === 调和处理 ===
        g1_mod, tau1 = harmonize_gradient(g1, [g2, g3])
        g2_mod, tau2 = harmonize_gradient(g2, [g1, g3])
        g3_mod, tau3 = harmonize_gradient(g3, [g1, g2])


        return rois, cls_prob, bbox_pred, rpn_loss_cls, rpn_loss_bbox, RCNN_loss_cls, RCNN_loss_bbox, rois_label, \
               DA_img_loss_cls, DA_ins_loss_cls, tgt_DA_img_loss_cls, tgt_DA_ins_loss_cls, DA_cst_loss, tgt_DA_cst_loss,tau1,tau2,tau3

    def _init_weights(self):
        def normal_init(m, mean, stddev, truncated=False):
            """
            weight initalizer: truncated normal and random normal.
            """
            # x is a parameter
            if truncated:
                m.weight.data.normal_().fmod_(2).mul_(stddev).add_(mean)  # not a perfect approximation
            else:
                m.weight.data.normal_(mean, stddev)
                m.bias.data.zero_()

        normal_init(self.RCNN_rpn.RPN_Conv, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_rpn.RPN_cls_score, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_rpn.RPN_bbox_pred, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_cls_score, 0, 0.01, cfg.TRAIN.TRUNCATED)
        normal_init(self.RCNN_bbox_pred, 0, 0.001, cfg.TRAIN.TRUNCATED)

    def create_architecture(self):
        self._init_modules()
        self._init_weights()
