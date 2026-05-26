import numpy as np

from utils import *
from metrics import MetronAtK
import random
import copy
from data import UserItemRatingDataset
from torch.utils.data import DataLoader


class Engine(object):
    """Engine for federated training & evaluation"""

    def __init__(self, config):
        self.config = config
        self._metron = MetronAtK(top_k=10)
        self.server_model_param = {}
        self.client_model_params = {}
        self.crit = torch.nn.BCELoss()

    def instance_user_train_loader(self, user_train_data):
        """Create user's train data loader"""
        dataset = UserItemRatingDataset(
            user_tensor=torch.LongTensor(user_train_data[0]),
            item_tensor=torch.LongTensor(user_train_data[1]),
            target_tensor=torch.FloatTensor(user_train_data[2])
        )
        return DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True)

    def fed_train_single_batch(self, model_client, batch_data, optimizers):
        """Train a single batch with single forward-backward pass"""
        _, items, ratings = batch_data[0], batch_data[1], batch_data[2]
        ratings = ratings.float()

        if self.config['use_cuda']:
            items, ratings = items.cuda(), ratings.cuda()

        # Unpack optimizers dynamically
        optimizer = optimizers[0]
        optimizer_i = optimizers[1]
        optimizer_lora = optimizers[2] if len(optimizers) > 2 else None
        optimizer_global = optimizers[3] if len(optimizers) > 3 else None
        
        # Zero gradients for all optimizers
        optimizer.zero_grad()
        optimizer_i.zero_grad()
        if optimizer_lora is not None:
            optimizer_lora.zero_grad()
        if optimizer_global is not None:
            optimizer_global.zero_grad()
        
        # Single forward pass
        ratings_pred = model_client(items)
        loss = self.crit(ratings_pred.view(-1), ratings)
        
        # Single backward pass (computes gradients for all parameters)
        loss.backward()
        
        # Update all components with their respective optimizers
        optimizer.step()        # Update predictor (MoE local experts + gating)
        optimizer_i.step()      # Update item embedding
        if optimizer_lora is not None:
            optimizer_lora.step()    # Update LoRA parameters
        if optimizer_global is not None:
            optimizer_global.step()  # Update global expert
        
        return model_client, loss.item()

    def aggregate_clients_params(self, round_user_params):
        """Aggregate client parameters via FedAvg"""
        for idx, user in enumerate(round_user_params.keys()):
            user_params = round_user_params[user]
            if idx == 0:
                self.server_model_param = copy.deepcopy(user_params)
            else:
                for key in user_params.keys():
                    self.server_model_param[key].data += user_params[key].data
        
        num_clients = len(round_user_params)
        for key in self.server_model_param.keys():
            self.server_model_param[key].data /= num_clients

    def fed_train_a_round(self, all_train_data, round_id):
        """Train one federated round"""
        # Sample participating clients
        if self.config['clients_sample_ratio'] <= 1:
            num_participants = int(self.config['num_users'] * self.config['clients_sample_ratio'])
            participants = random.sample(range(self.config['num_users']), num_participants)
        else:
            participants = random.sample(range(self.config['num_users']), self.config['clients_sample_num'])

        round_participant_params = {}
        all_loss = {}

        # Train each participating client
        for user in participants:
            loss = 0
            model_client = copy.deepcopy(self.model)
            
            # Load parameters from previous round
            if round_id != 0:
                user_param_dict = copy.deepcopy(self.model.state_dict())
                if user in self.client_model_params.keys():
                    for key in self.client_model_params[user].keys():
                        user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()
                # Update item embedding from server
                user_param_dict['embedding_item.weight'] = copy.deepcopy(
                    self.server_model_param['embedding_item.weight'].data).cuda()
                model_client.load_state_dict(user_param_dict)
            
            # Optimizers for predictor, embedding, and LoRA
            optimizer = torch.optim.SGD(
                model_client.affine_output.parameters(),
                lr=self.config['lr'], 
                weight_decay=self.config['l2_regularization']
            )
            optimizer_i = torch.optim.SGD(
                model_client.embedding_item.parameters(),
                lr=self.config['lr'] * self.config['num_items'] * self.config['lr_eta'],
                weight_decay=self.config['l2_regularization']
            )
            
            # Build optimizer list
            optimizers = [optimizer, optimizer_i]
            
            # Add LoRA optimizer if enabled
            if self.config.get('use_lora', True) and hasattr(model_client, 'lora_layer'):
                lora_lr = self.config.get('lora_lr', self.config['lr'])
                optimizer_lora = torch.optim.SGD(
                    model_client.lora_layer.parameters(),
                    lr=lora_lr,
                    weight_decay=self.config['l2_regularization']
                )
                optimizers.append(optimizer_lora)
            
            # Add global expert optimizer if enabled
            if self.config.get('use_global_expert', True) and hasattr(model_client.affine_output, 'eg_fc1'):
                global_lr = self.config.get('global_expert_lr', self.config['lr'])
                global_params = list(model_client.affine_output.eg_fc1.parameters()) + \
                               list(model_client.affine_output.eg_fc2.parameters())
                optimizer_global = torch.optim.SGD(
                    global_params,
                    lr=global_lr,
                    weight_decay=self.config['l2_regularization']
                )
                optimizers.append(optimizer_global)

            # Local training
            user_train_data = [all_train_data[0][user], all_train_data[1][user], all_train_data[2][user]]
            user_dataloader = self.instance_user_train_loader(user_train_data)
            model_client.train()
            sample_num = 0
            
            for epoch in range(self.config['local_epoch']):
                for batch in user_dataloader:
                    model_client, loss_u = self.fed_train_single_batch(model_client, batch, optimizers)
                    loss += loss_u * len(batch[0])
                    sample_num += len(batch[0])
                all_loss[user] = loss / sample_num
            
            # Store client parameters
            client_param = model_client.state_dict()
            self.client_model_params[user] = copy.deepcopy(client_param)
            
            # Move to CPU and apply noise if needed
            for key in self.client_model_params[user].keys():
                self.client_model_params[user][key] = self.client_model_params[user][key].data.cpu()
                if key == "embedding_item.weight" and self.config['noise'] != 0:
                    if self.config['noise_function'] == "laplace_function":
                        self.client_model_params[user][key] -= laplace_function(
                            self.config['noise'], self.client_model_params[user][key])
                    elif self.config['noise_function'] == "gauss_function":
                        self.client_model_params[user][key] -= gauss_function(
                            self.config['noise'], self.client_model_params[user][key])
            
            # Prepare params for aggregation (aggregate: embedding + global expert; local: local experts + gating + lora)
            round_participant_params[user] = copy.deepcopy(self.client_model_params[user])
            for param_key in list(round_participant_params[user].keys()):
                # Keep only embedding and global expert (eg_fc1, eg_fc2)
                if 'affine_output' in param_key:
                    if not ('eg_fc1' in param_key or 'eg_fc2' in param_key):
                        del round_participant_params[user][param_key]
                elif 'lora_layer' in param_key:
                    del round_participant_params[user][param_key]
        
        # Server-side aggregation
        self.aggregate_clients_params(round_participant_params)
        return all_loss

    def fed_evaluate(self, evaluate_data):
        """Evaluate all clients on test data"""
        test_users, test_items = evaluate_data[0], evaluate_data[1]
        negative_users, negative_items = evaluate_data[2], evaluate_data[3]
        
        # Ground truth: 1 positive + 99 negatives
        ratings = torch.FloatTensor([1] + [0] * 99)
        if self.config['use_cuda']:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            ratings = ratings.cuda()
        
        test_scores = None
        negative_scores = None
        all_loss = {}
        
        for user in range(self.config['num_users']):
            user_model = copy.deepcopy(self.model)
            
            # Load user's personalized parameters
            if user in self.client_model_params.keys():
                user_param_dict = copy.deepcopy(self.client_model_params[user])
                for key in user_param_dict.keys():
                    user_param_dict[key] = user_param_dict[key].data.cuda()
            else:
                user_param_dict = copy.deepcopy(self.model.state_dict())
            
            user_model.load_state_dict(user_param_dict)
            user_model.eval()
            
            with torch.no_grad():
                test_item = test_items[user: user + 1]
                negative_item = negative_items[user*99: (user+1)*99]
                
                test_score = user_model(test_item)
                negative_score = user_model(negative_item)
                
                if user == 0:
                    test_scores = test_score
                    negative_scores = negative_score
                else:
                    test_scores = torch.cat((test_scores, test_score))
                    negative_scores = torch.cat((negative_scores, negative_score))
                
                ratings_pred = torch.cat((test_score, negative_score))
                loss = self.crit(ratings_pred.view(-1), ratings)
                all_loss[user] = loss.item()
        
        if self.config['use_cuda']:
            test_users = test_users.cpu()
            test_items = test_items.cpu()
            test_scores = test_scores.cpu()
            negative_users = negative_users.cpu()
            negative_items = negative_items.cpu()
            negative_scores = negative_scores.cpu()
        
        self._metron.subjects = [
            test_users.data.view(-1).tolist(),
            test_items.data.view(-1).tolist(),
            test_scores.data.view(-1).tolist(),
            negative_users.data.view(-1).tolist(),
            negative_items.data.view(-1).tolist(),
            negative_scores.data.view(-1).tolist()
        ]
        hit_ratio, ndcg = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        return hit_ratio, ndcg, all_loss



def laplace_function(lambda_, x):
    return (1 / (2 * lambda_)) * np.e ** (-1 * (np.abs(x) / lambda_))


def gauss_function(lambda_, x):
    return (1 / np.sqrt(2 * lambda_) * lambda_) * np.e ** (-1 * (np.square(x) / (2 * np.square(lambda_))))
