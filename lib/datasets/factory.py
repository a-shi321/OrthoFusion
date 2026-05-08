# --------------------------------------------------------
# Fast R-CNN
# Copyright (c) 2015 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ross Girshick
# --------------------------------------------------------

"""Factory method for easily getting imdbs by name."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

__sets = {}
from datasets.cityscape import cityscape
from datasets.foggy_cityscape import foggy_cityscape

from datasets.ct import ct
from datasets.clinicdb import clinicdb
from datasets.etis import etis
from datasets.asei import asei
from datasets.gliobla import gliobla

###########################################
for year in ['2007']:
  for split in ['train_s', 'test_t','test_s', 'train_t', 'train_cg_fg']:
    name = 'cityscape_{}_{}'.format(year, split)
    __sets[name] = (lambda split=split: cityscape(split, year))

for year in ['2007']:
  for split in ['train_s', 'test_t','test_s', 'train_t', 'test_t_gaussian','train_t_gaussian']:
    name = 'gliobla_{}_{}'.format(year, split)
    __sets[name] = (lambda split=split: gliobla(split, year))




for year in ['2007']:
  for split in ['train_s', 'test_t','test_s', 'train_t', 'test_t_gaussian','train_t_gaussian']:
    name = 'ct_{}_{}'.format(year, split)
    __sets[name] = (lambda split=split: ct(split, year))


for year in ['2007','2012']:
  for split in ['train_s','test_s','train_all']:
    name = 'clinicdb_{}_{}'.format(year, split)
    __sets[name] = (lambda split=split: clinicdb(split, year))

for year in ['2007']:
  for split in ['train_t','test_t','train_t_all','test_t_2',]:
    name = 'etis_{}_{}'.format(year, split)
    __sets[name] = (lambda split=split: etis(split, year))

for year in ['2007']:
  for split in ['train_t','test_t','train_t_all']:
    name = 'asei_{}_{}'.format(year, split)
    __sets[name] = (lambda split=split: asei(split, year))

def get_imdb(name):
  """Get an imdb (image database) by name."""
  if name not in __sets:
    raise KeyError('Unknown dataset: {}'.format(name))
  return __sets[name]()


def list_imdbs():
  """List all registered imdbs."""
  return list(__sets.keys())
