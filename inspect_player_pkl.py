import pickle

try:
    with open('reuseable/player_detections.pkl', 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded player data type: {type(data)}")
    print(f"Length: {len(data)}")
    if len(data) > 0:
        print(f"First item type: {type(data[0])}")
        print(f"First item: {data[0]}")
except Exception as e:
    print(f"Error: {e}")
