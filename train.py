import pandas as pd
import numpy as np
import datetime
import os
import argparse
import matplotlib.pyplot as plt
from mlp import MLPEngine
from data_source import SampleGenerator
from utils import *

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4"
# Training settings
parser = argparse.ArgumentParser()
parser.add_argument('--clients_sample_ratio', type=float, default=1.0)
parser.add_argument('--clients_sample_num', type=int, default=0)
parser.add_argument('--num_round', type=int, default=100)
parser.add_argument('--local_epoch', type=int, default=1)
parser.add_argument('--lr_eta', type=int, default=80)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--optimizer', type=str, default='sgd')
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--dataset', type=str, default='lastfm-2k')
parser.add_argument('--num_users', type=int)
parser.add_argument('--num_items', type=int)
parser.add_argument('--latent_dim', type=int, default=32, help='Item embedding dimension')
parser.add_argument('--hidden_dim', type=int, default=16, help='MoE predictor hidden dimension')
parser.add_argument('--use_lora', type=bool, default=True, help='Use LoRA adaptation on embeddings')
parser.add_argument('--lora_rank', type=int, default=4, help='LoRA rank (2-8 recommended)')
parser.add_argument('--lora_lr', type=float, default=0.1, help='LoRA learning rate')
parser.add_argument('--use_global_expert', type=bool, default=True, help='Use global shared expert')
parser.add_argument('--global_expert_lr', type=float, default=0.1, help='Global expert learning rate')
parser.add_argument('--num_negative', type=int, default=4)
parser.add_argument('--l2_regularization', type=float, default=0.)
parser.add_argument('--use_cuda', type=bool, default=True)
parser.add_argument('--noise', type=float, default=0.)
parser.add_argument('--noise_function', type=str, default="gauss_function")
parser.add_argument('--device_id', type=int, default=1)
args = parser.parse_args()

# Model.
config = vars(args)
if config['dataset'] == 'ml-1m':
    config['num_users'] = 6040
    config['num_items'] = 3706
elif config['dataset'] == 'ml-100k':
    config['num_users'] = 943
    config['num_items'] = 1682
elif config['dataset'] == 'lastfm-2k':
    config['num_users'] = 1600
    config['num_items'] = 12454
elif config['dataset'] == 'amazon':
    config['num_users'] = 8072
    config['num_items'] = 11830
else:
    pass
engine = MLPEngine(config)

# Logging.
path = 'log/'
current_time = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
logname = os.path.join(path, current_time + '.txt')
initLogging(logname)

# load data.
dataset_dir = "./data/" + config['dataset'] + "/" + "ratings.dat"
if config['dataset'] == "ml-1m":
    rating = pd.read_csv(dataset_dir, sep='::', header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "ml-100k":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "lastfm-2k":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
elif config['dataset'] == "amazon":
    rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    rating = rating.sort_values(by='uid', ascending=True)
else:
    pass
# Reindex
user_id = rating[['uid']].drop_duplicates().reindex()
user_id['userId'] = np.arange(len(user_id))
rating = pd.merge(rating, user_id, on=['uid'], how='left')
item_id = rating[['mid']].drop_duplicates()
item_id['itemId'] = np.arange(len(item_id))
rating = pd.merge(rating, item_id, on=['mid'], how='left')
rating = rating[['userId', 'itemId', 'rating', 'timestamp']]
logging.info('Range of userId is [{}, {}]'.format(rating.userId.min(), rating.userId.max()))
logging.info('Range of itemId is [{}, {}]'.format(rating.itemId.min(), rating.itemId.max()))

# DataLoader for training
sample_generator = SampleGenerator(ratings=rating)
validate_data = sample_generator.validate_data
test_data = sample_generator.test_data

logging.info('MoE+SGE Model - latent_dim={}, hidden_dim={}, use_lora={}, lora_rank={}, lora_lr={}, use_global_expert={}, global_expert_lr={}'.format(
    config['latent_dim'], config.get('hidden_dim', 16), 
    config.get('use_lora', True), config.get('lora_rank', 4), config.get('lora_lr', 0.1),
    config.get('use_global_expert', True), config.get('global_expert_lr', 0.1)))

hit_ratio_list = []
ndcg_list = []
val_hr_list = []
val_ndcg_list = []
train_loss_list = []
test_loss_list = []
val_loss_list = []
best_hr = 0
final_test_round = 0
# print(engine.model.state_dict().keys())
for round in range(config['num_round']):
    logging.info('-' * 80)
    logging.info('Round {} starts !'.format(round))

    all_train_data = sample_generator.store_all_train_data(config['num_negative'])
    logging.info('-' * 80)
    logging.info('Training phase!')
    tr_loss = engine.fed_train_a_round(all_train_data, round_id=round)
    train_loss_list.append(tr_loss)

    logging.info('-' * 80)
    logging.info('Testing phase!')
    hit_ratio, ndcg, te_loss = engine.fed_evaluate(test_data)
    test_loss_list.append(te_loss)
    logging.info('[Testing Epoch {}] HR = {:.4f}, NDCG = {:.4f}'.format(round, hit_ratio, ndcg))
    hit_ratio_list.append(hit_ratio)
    ndcg_list.append(ndcg)

    logging.info('-' * 80)
    logging.info('Validating phase!')
    val_hit_ratio, val_ndcg, v_loss = engine.fed_evaluate(validate_data)
    val_loss_list.append(v_loss)
    logging.info(
        '[Evluating Epoch {}] HR = {:.4f}, NDCG = {:.4f}'.format(round, val_hit_ratio, val_ndcg))
    val_hr_list.append(val_hit_ratio)
    val_ndcg_list.append(val_ndcg)

    if hit_ratio >= best_hr:
        best_hr = hit_ratio
        final_test_round = round

current_time = datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')
str = current_time + '-' + 'MoE-SGE-' + 'latent_dim: ' + str(config['latent_dim']) + '-' + \
      'hidden_dim: ' + str(config.get('hidden_dim', 16)) + '-' + \
      'use_lora: ' + str(config.get('use_lora', True)) + '-' + \
      'lora_rank: ' + str(config.get('lora_rank', 4)) + '-' + \
      'lora_lr: ' + str(config.get('lora_lr', 0.1)) + '-' + \
      'use_global_expert: ' + str(config.get('use_global_expert', True)) + '-' + \
      'global_expert_lr: ' + str(config.get('global_expert_lr', 0.1)) + '-' + \
      'lr: ' + str(config['lr']) + '-' + \
      'clients_sample_ratio: ' + str(config['clients_sample_ratio']) + '-' + 'num_round: ' + str(config['num_round']) + '-' + \
      'negatives: ' + str(config['num_negative']) + '-' + 'lr_eta: ' + str(config['lr_eta']) + '-' + \
      'batch_size: ' + str(config['batch_size']) + '-' + 'hr: ' + str(hit_ratio_list[final_test_round]) + '-' + \
      'ndcg: ' + str(ndcg_list[final_test_round]) + '-' + 'best_round: ' + str(final_test_round) + '-' + \
      'optimizer: ' + config['optimizer'] + '-' + 'l2_regularization: ' + str(config['l2_regularization'])
file_name = "sh_result/"+config['dataset']+".txt"
with open(file_name, 'a') as file:
    file.write(str + '\n')

logging.info('MoE+SGE Model Training Complete')
logging.info('clients_sample_ratio: {}, lr_eta: {}, bz: {}, lr: {}, dataset: {}, latent_dim: {}, hidden_dim: {}, use_lora: {}, lora_rank: {}, lora_lr: {}, use_global_expert: {}, global_expert_lr: {}, negatives: {}'.
             format(config['clients_sample_ratio'], config['lr_eta'], config['batch_size'], config['lr'],
                    config['dataset'], config['latent_dim'], config.get('hidden_dim', 16), 
                    config.get('use_lora', True), config.get('lora_rank', 4), config.get('lora_lr', 0.1),
                    config.get('use_global_expert', True), config.get('global_expert_lr', 0.1), config['num_negative']))


logging.info('hit_list: {}'.format(hit_ratio_list))
logging.info('ndcg_list: {}'.format(ndcg_list))
logging.info('Best test hr: {}, ndcg: {} at round {}'.format(hit_ratio_list[final_test_round],
                                                             ndcg_list[final_test_round],
                                                             final_test_round))

# Save training results
results_dir = os.path.join('log', 'results')
os.makedirs(results_dir, exist_ok=True)

# Save metrics to CSV
results_df = pd.DataFrame({
    'round': list(range(config['num_round'])),
    'train_loss': [loss if isinstance(loss, float) else np.mean(list(loss.values())) for loss in train_loss_list],
    'test_loss': [np.mean(list(loss.values())) for loss in test_loss_list],
    'val_loss': [np.mean(list(loss.values())) for loss in val_loss_list],
    'test_hr': hit_ratio_list,
    'test_ndcg': ndcg_list,
    'val_hr': val_hr_list,
    'val_ndcg': val_ndcg_list
})
csv_path = os.path.join(results_dir, current_time + '_metrics.csv')
results_df.to_csv(csv_path, index=False)
logging.info('Saved metrics to {}'.format(csv_path))

# Plot 1: Train Loss vs Training Round
plt.figure(figsize=(10, 6))
plt.plot(results_df['round'], results_df['train_loss'], label='Train Loss', marker='o', markersize=4, linewidth=2, color='#1f77b4')
plt.xlabel('Training Round', fontsize=12)
plt.ylabel('Train Loss', fontsize=12)
plt.title('Train Loss vs Training Round', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
loss_plot_path = os.path.join(results_dir, current_time + '_loss.png')
plt.savefig(loss_plot_path, dpi=300)
plt.close()
logging.info('Saved loss plot to {}'.format(loss_plot_path))

# Plot 2: Val HR@10 vs Training Round
plt.figure(figsize=(10, 6))
plt.plot(results_df['round'], results_df['val_hr'], label='Val HR@10', marker='o', markersize=4, linewidth=2, color='#ff7f0e')
plt.xlabel('Training Round', fontsize=12)
plt.ylabel('Val HR@10', fontsize=12)
plt.title('Validation HR@10 vs Training Round', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
hr_plot_path = os.path.join(results_dir, current_time + '_hr.png')
plt.savefig(hr_plot_path, dpi=300)
plt.close()
logging.info('Saved HR@10 plot to {}'.format(hr_plot_path))

# Plot 3: Val NDCG@10 vs Training Round
plt.figure(figsize=(10, 6))
plt.plot(results_df['round'], results_df['val_ndcg'], label='Val NDCG@10', marker='o', markersize=4, linewidth=2, color='#2ca02c')
plt.xlabel('Training Round', fontsize=12)
plt.ylabel('Val NDCG@10', fontsize=12)
plt.title('Validation NDCG@10 vs Training Round', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
ndcg_plot_path = os.path.join(results_dir, current_time + '_ndcg.png')
plt.savefig(ndcg_plot_path, dpi=300)
plt.close()
logging.info('Saved NDCG@10 plot to {}'.format(ndcg_plot_path))

logging.info('All results saved to {}'.format(results_dir))
