#!/bin/sh

CUDA_VISIBLE_DEVICES=1 python train.py --model_name=FETR-ly4-dim144-bs4-aug-move \
                                        --model_type=FETR \
                                        --img_size=112 \
                                        --fingertip_feature_dim=144 \
                                        --data_type=english \
                                        --optimizer_type=adam \
                                        --optimizer_type=adam \
                                        --batch_size=4 \
                                        --num_workers=12 \
                                        --data_path_train=/media/cvmt/T7/tra_rec/wita/english/train \
                                        --data_path_val=/media/cvmt/T7/tra_rec/wita/english/test \
                                        --data_path_test=/media/cvmt/edd80d14-3b1c-4d1e-b813-8ceba7188c1b/WiTA/english/test \
                                        --learning_rate=1e-3 \
                                        --data_augment=True


# CUDA_VISIBLE_DEVICES=0 python train.py --model_name=FETR-kor-ly4-dim144-bs4-move \
#                                         --model_type=FETR \
#                                         --img_size=112 \
#                                         --fingertip_feature_dim=144 \
#                                         --data_type=korean \
#                                         --optimizer_type=adam \
#                                         --optimizer_type=adam \
#                                         --batch_size=4 \
#                                         --num_workers=12 \
#                                         --data_path_train=/media/cvmt/T7/tra_rec/wita_korean/train \
#                                         --data_path_val=/media/cvmt/T7/tra_rec/wita_korean/test \
#                                         --data_path_test=/media/cvmt/T7/tra_rec/wita_korean/test \
#                                         --learning_rate=1e-3 \
#                                         --data_augment=True