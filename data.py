###############
### 导入模块 ###
###############
import torch
import random
import pandas as pd

from torch.utils.data import Dataset
from copy             import deepcopy

random.seed(0)



#######################################
### 将完整的训练集按用户分成子训练数据集 ######
#######################################
class UserItemRatingDataset(Dataset):
    def __init__(self, user_tensor, item_tensor, target_tensor):
        """
        args:
            target_tensor: torch.Tensor, the corresponding rating for <user, item> pair
        """
        self.user_tensor   = user_tensor
        self.item_tensor   = item_tensor
        self.target_tensor = target_tensor
    def __getitem__(self, index):
        return self.user_tensor[index], self.item_tensor[index], self.target_tensor[index]
    def __len__(self):
        return self.user_tensor.size(0)



############################################
### 将完整的数据集分成训练、验证、测试三个部分 ###
############################################
class SampleGenerator(object):
    def __init__(self, ratings):
        assert 'userId' in ratings.columns
        assert 'itemId' in ratings.columns
        assert 'rating' in ratings.columns

        self.ratings            = ratings
        self.preprocess_ratings = self._binarize(ratings)
        self.user_pool          = set(self.ratings['userId'].unique())
        self.item_pool          = set(self.ratings['itemId'].unique())
        self.negatives          = self._sample_negative(ratings)
        self.train_ratings, self.val_ratings, self.test_ratings = self.split_loo(self.preprocess_ratings)

    #############
    ### 二值化 ###
    #############
    def _binarize(self, ratings):
        ratings = deepcopy(ratings)
        ratings['rating'][ratings['rating'] > 0] = 1.0
        return ratings

    ###############################################################
    ### 从用户未交互的项目中随机抽取 198 个负样本集合用于验证集和测试集 ###
    ###############################################################
    def _sample_negative(self, ratings):
        interact_status                         = ratings.groupby('userId')['itemId'].apply(set).reset_index().rename(
            columns={'itemId': 'interacted_items'}
        )
        interact_status['negative_items']       = interact_status['interacted_items'].apply(lambda x: self.item_pool - x)
        min_negative_items                      = interact_status['negative_items'].apply(len).min()
        if min_negative_items < 198:
            raise ValueError(f"用户未交互项目数量不足，最少需要 198 个，但发现最少只有{min_negative_items}个")
        interact_status['negative_samples']     = interact_status['negative_items'].apply(lambda x: random.sample(list(x), 198))
        # 为训练集保留所有未交互的项目（除了用于验证集和测试集的 198 个）
        interact_status['train_negative_items'] = interact_status.apply(
            lambda row: row['negative_items'] - set(row['negative_samples']), axis=1
        )
        return interact_status[['userId', 'negative_items', 'negative_samples', 'train_negative_items']]

    ##################################################################################
    ### 留一法划分数据集：最近交互项目为测试集，第二交互的项目为验证集，之前交互的项目为训练集 ###
    ##################################################################################
    def split_loo(self, ratings):
        ratings['rank_latest'] = ratings.groupby(['userId'])['timestamp'].rank(method='first',ascending=False)
        test  = ratings[ratings['rank_latest'] == 1]
        val   = ratings[ratings['rank_latest'] == 2]
        train = ratings[ratings['rank_latest'] >  2]

        assert train['userId'].nunique() == test['userId'].nunique() == val['userId'].nunique()
        assert len(train) + len(test) + len(val) == len(ratings)

        return train[['userId', 'itemId', 'rating']], val[['userId', 'itemId', 'rating']], test[['userId', 'itemId', 'rating']]

    ###########################################################################################################################
    ### 将完整的训练数据处理为合适的列表格式，每一个正样本对应 config['num_negative'] 个负样本，负样本是从训练集专用的负样本池中随机抽取的 ###
    ###########################################################################################################################
    def store_all_train_data(self, num_negatives):
        users, items, ratings = [], [], []
        train_ratings         = pd.merge(self.train_ratings, self.negatives[['userId','train_negative_items']], on='userId')
        min_train_negatives   = train_ratings['train_negative_items'].apply(len).min()
        if min_train_negatives < num_negatives:
            raise ValueError(f"用户训练集负样本池不足，需要{num_negatives}个，但发现最少只有{min_train_negatives}个")
        train_ratings['negatives'] = train_ratings['train_negative_items'].apply(lambda x: random.sample(list(x), num_negatives))

        single_user = []
        user_item   = []
        user_rating = []

        grouped_train_ratings = train_ratings.groupby('userId')
        for userId, user_train_ratings in grouped_train_ratings:
            user_length = len(user_train_ratings)
            for row in user_train_ratings.itertuples():
                single_user.append(int(row.userId))
                user_item.append(int(row.itemId))
                user_rating.append(float(row.rating))

                for i in range(num_negatives):
                    single_user.append(int(row.userId))
                    user_item.append(int(row.negatives[i]))
                    user_rating.append(float(0))
            assert len(single_user) == len(user_item) == len(user_rating)
            assert (1 + num_negatives) * user_length == len(single_user)
            users.append(single_user)
            items.append(user_item)
            ratings.append(user_rating)
            single_user = []
            user_item = []
            user_rating = []

        assert len(users) == len(items) == len(ratings)

        return [users, items, ratings]

    #####################################################################################
    ### 创建验证集：只有 1 个正样本，对应 99 个负样本，负样本是从 198 个未交互的项目中对半抽取的 ###
    #####################################################################################
    @property
    def validate_data(self):
        val_ratings = pd.merge(self.val_ratings, self.negatives[['userId', 'negative_samples']],on='userId')
        val_users, val_items, negative_users, negative_items = [], [], [], []

        for row in val_ratings.itertuples():
            val_users.append(int(row.userId))
            val_items.append(int(row.itemId))
            for i in range(int(len(row.negative_samples) / 2)):
                negative_users.append(int(row.userId))
                negative_items.append(int(row.negative_samples[i]))
        assert  len(val_users) == len(val_items)
        assert  len(negative_users) == len(negative_items)
        assert  99 * len(val_users) == len(negative_users)
        assert  val_users == sorted(val_users)

        return [
            torch.LongTensor(val_users),
            torch.LongTensor(val_items),
            torch.LongTensor(negative_users),
            torch.LongTensor(negative_items)
        ]

    #####################################################################################
    ### 创建测试集：只有 1 个正样本，对应 99 个负样本，负样本是从 198 个未交互的项目中对半抽取的 ###
    #####################################################################################
    @property
    def test_data(self):
        test_ratings = pd.merge(self.test_ratings, self.negatives[['userId', 'negative_samples']],on='userId')
        test_users, test_items, negative_users, negative_items = [], [], [], []
        for row in test_ratings.itertuples():
            test_users.append(int(row.userId))
            test_items.append(int(row.itemId))
            for i in range(int(len(row.negative_samples) / 2), len(row.negative_samples)):
                negative_users.append(int(row.userId))
                negative_items.append(int(row.negative_samples[i]))
        assert len(test_users) == len(test_items)
        assert len(negative_users) == len(negative_items)
        assert 99 * len(test_users) == len(negative_users)
        assert test_users == sorted(test_users)
        return [
            torch.LongTensor(test_users),
            torch.LongTensor(test_items),
            torch.LongTensor(negative_users),
            torch.LongTensor(negative_items)
        ]