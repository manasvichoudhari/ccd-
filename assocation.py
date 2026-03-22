# Association Rule Mining using Apriori

# Step 1: Import libraries
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Step 2: Create dataset (Market Basket)
data = {
    'Milk':    [1, 0, 1, 1, 0],
    'Bread':   [1, 1, 1, 0, 1],
    'Butter':  [0, 1, 1, 1, 0],
    'Cheese':  [1, 0, 1, 1, 1]
}

df = pd.DataFrame(data)

# Step 3: Apply Apriori
frequent_items = apriori(df, min_support=0.4, use_colnames=True)

print("Frequent Itemsets:")
print(frequent_items)

# Step 4: Generate Association Rules
rules = association_rules(frequent_items, metric="confidence", min_threshold=0.6)

print("\nAssociation Rules:")
print(rules)