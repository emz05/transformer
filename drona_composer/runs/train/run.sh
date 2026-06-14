#!/bin/bash
source /etc/profile

cd /scratch/user/em_ily/drona_composer/runs/train
 
/sw/local/bin/sbatch train.job 
