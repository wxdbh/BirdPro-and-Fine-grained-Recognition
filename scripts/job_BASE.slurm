#!/bin/bash 
#SBATCH -J STDIN_0530_130556
#SBATCH -p NV_RTX4090
#SBATCH -N 1
#SBATCH --ntasks-per-node=10
#SBATCH --time 08:00:00
#SBATCH --comment={secretLevel:,appType:BASE}
###SBATCH -o std.out.%j
###SBATCH -e std.err.%j
#SBATCH -o /public/home/cit_bohandeng/deeplearning/OFM_ACAF_VCE-main/scripts/std.out.%j
#SBATCH -e /public/home/cit_bohandeng/deeplearning/OFM_ACAF_VCE-main/scripts/std.err.%j
#SBATCH --job-name=93
#SBATCH --output=/public/home/cit_bohandeng/deeplearning/output/logs/slurm-%j.out
#SBATCH --error=/public/home/cit_bohandeng/deeplearning/output/logs/slurm-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --partition=NV_RTX4090
#SBATCH --mem=24GB
#SBATCH --gres=gpu:1
#SBATCH --time=1:00:00
#SBATCH --export=ALL,CUDA_VISIBLE_DEVICES=0

#########################################################
### Slurm scripts for Sugon Portal_5.0 of BASE
### Version 1.0    |  2019-09-09  |  created by Zhang Guoliang
### Version 1.0.1  |  2020-11-24  |  modified by Zhang Guoliang
#########################################################

### Get parameters from GUI

MIDFILE_DIR=/public/home/cit_bohandeng/deeplearning/OFM_ACAF_VCE-main/scripts/.portal_STDIN_0530_130556
source $MIDFILE_DIR/job_portal.var
source $MIDFILE_DIR/job_interface.var

### Set basic var   ### MARK_slurm2pbs

JOBID=$SLURM_JOB_ID                                  ### slurm2pbs
NP=$SLURM_NPROCS                                     ### slurm2pbs
NNODE=`srun hostname | sort | uniq | wc -l`          ### slurm2pbs

LOG_FILE=$WORK_DIR/job_${JOB_NAME}_${JOBID}.log
HOST_FILE=$WORK_DIR/job_${JOB_NAME}_${JOBID}_${NP}c_${NNODE}n.ma 

srun hostname | sort | uniq -c |awk '{print $2":"$1}' > $HOST_FILE  ### slurm2pbs

### Write basic job infomations

echo -e "The start time is: `date +"%Y-%m-%d %H:%M:%S"` \n" | tee -a $LOG_FILE 
echo -e "My job ID is: $JOBID \n" | tee -a $LOG_FILE  
echo -e "The total cores is: $NP \n" | tee -a $LOG_FILE 
echo -e "The hosts is: \n" | tee -a $LOG_FILE
cat $HOST_FILE | tee -a $LOG_FILE
echo -e "\n"  | tee -a $LOG_FILE 

### Run APP

  # MARK_CMD  #Don't delete this line!!!


  # MARK_BASH #Don't delete this line!!!
sh $BASH_FILE

if [ $? -ne 0 ]; then
  exit 1
fi
echo The end time is: `date +"%Y-%m-%d %H:%M:%S"` | tee -a $LOG_FILE   

