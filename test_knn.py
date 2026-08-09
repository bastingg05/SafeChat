from chat_server import classify

# Test 1: Food Context
print("Test 1: Food Context")
print(classify("pooriyum kadala curryum nalla taste aanu"))
print("-" * 50)

# Test 2: No Food Context
print("Test 2: No Food Context (Should be evaluated normally by AI)")
print(classify("nee oru poori aanu"))
print("-" * 50)
