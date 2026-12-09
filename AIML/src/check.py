list_1 = [1,22,44,5,4]

max_num = list_1[0]
for i in range(1,len(list_1)):
    print(i)
    if list_1[i] > max_num:
        max_num = list_1[i]

print(f"max number is {max_num}")


