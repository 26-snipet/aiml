import pandas as pd
file_path = "data/mental_health_dataset.csv"
df = pd.read_csv(file_path)

#-------data auditing----------------------------------
df = df.rename(columns={"depression_label":"depression_level"})
df["platform_usage"] = df["platform_usage"].replace({"TikTok":"Snapchat"})
#-------------------------------------------------------

#----------insepction---------------------------

funcs = [("1.Dataset Shape" ,lambda:print(f"rows: {df.shape[0]} , columns:{df.shape[1]}")) , 
         ("2.Column types and nulls:" , lambda:df.info()),
         ("3.First five row preview:" , lambda:print(df.head())),
         ("4.Stats:" , lambda:print(df.describe())),
         ("5.unique vals:" ,lambda:print(df.nunique())),
         ("6.Duplicated.vals",lambda:print(f"there are {df.duplicated().sum()} duplicated values"))
          ]

for i, j  in funcs:
    print("="*40)
    print(i)
    print("\n")
    j()
    print("="*40)


def value_check(df):

 if(df.duplicated().sum() == 0 and df.isnull().sum().sum() == 0 ):
    print("Data is clean , good to go!")
 else:
    print("data needs to be cleaned")
value_check(df)

df.to_csv(file_path, index=False)

print("CSV file updated successfully!")


    







