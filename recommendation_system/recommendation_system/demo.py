import numpy as np
from lightfm.datasets import fetch_movielens
from lightfm import LightFM
import zipfile

# fetch data
data = fetch_movielens(min_rating=4.0)

# fix LightFM's bug: dtype=str creates <U1, truncating titles to 1 char
# read titles directly from the cached zip file
zip_path = "/Users/jamesapuyan/lightfm_data/movielens100k/movielens.zip"  # update after find command

movie_titles = {}
with zipfile.ZipFile(zip_path) as zf:
    with zf.open("ml-100k/u.item") as f:
        for line in f.read().decode(errors="ignore").split("\n"):
            if line:
                parts = line.split("|")
                iid = int(parts[0]) - 1  # zero-based
                title = parts[1]
                movie_titles[iid] = title

# rebuild item_labels as full-length object array
num_items = data['train'].shape[1]
item_labels = np.empty(num_items, dtype=object)
for iid, title in movie_titles.items():
    item_labels[iid] = title
data['item_labels'] = item_labels

print("Label check:", data['item_labels'][:3])

# print training and testing data
print(repr(data['train']))
print(repr(data['test']))

# create model
model = LightFM(loss='warp')

# train model
model.fit(data['train'], epochs=30, num_threads=2)

def sample_recommendation(model, data, user_ids):

    n_users, n_items = data['train'].shape

    for user_id in user_ids:

        known_positives = data['item_labels'][data['train'].tocsr()[user_id].indices]
        scores = model.predict(user_id, np.arange(n_items))
        top_items = data['item_labels'][np.argsort(-scores)]

        print("User %s" % user_id)
        print("     Known positives:")
        for x in known_positives[:3]:
            print("           %s" % x)

        print("     Recommend:")
        for x in top_items[:3]:
            print("           %s" % x)

sample_recommendation(model, data, [3, 25, 450])