from actions import *

print("hello world!")

def save_data(clip_data):
    #print(os.getcwd())
    os.chdir("esme_coefficients") #change to correct folder

    filename = clip_data["id"]

    chunk_to_save = {
        "data" : clip_data["features"],
        "label" : clip_data["name"]
    }

    try:
        data_file = open(filename, 'wb')
        pickle.dump(chunk_to_save, data_file)
        data_file.close()
    except:
        print("Unable to save to file...")

    os.chdir("..") #change back to correct folder

def set_up_audio():
    #first, get the audio files set up
    all_folders = fetch_all_folders("esme_audio")
    test_audio = extract_test_audio(all_folders)

    #play_audio(test_audio[0]["r"], test_audio[0]["fs"])

    num_file = 1
    #audio files now saved, time for processing
    for audio in test_audio:
        print("Processing file " + str(num_file) + " | ID: " + audio["id"])

        y = audio["r"]
        sr = audio["fs"]
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

        #print(f"MFCCs shape: {mfccs.shape}")
        #print(f"Number of MFCCs: {mfccs.shape[0]}")
        #print(f"Number of frames: {mfccs.shape[1]}")

        processed_audio = {
            "name" : audio["name"],
            "id" : audio["id"],
            "fs" : audio["fs"],
            "r" : audio["r"],
            "MFCC" : mfccs
        }

        #processed_audio = process_data(audio)
        #print(np.shape(processed_audio["MFCC"]))
        save_to_file(processed_audio)
        num_file += 1


def process_visual():
    print("Processing Data...")

    #first, collect all the data
    folders = fetch_all_folders("test_extraction")
    all_data = fetch_all_videos(folders)
    num = 1

    for clip in all_data:
        print("Processing data for " + str(clip["id"]))
        clip["frames"] = cut_mouths(clip) #cutting out the mouths from each clip
        #then we want to get the feature vectors for each frame

        #within each frame, we want to split the mouth into equal chunks of 8
        clip_features = []
        for frame in clip["frames"]:
            #a frame is made up of the mouth image and the height/width
            #print(frame)
            features = []
            frame_blocks = split_into_blocks(frame[0])
            #print(frame[1]) #the height and width of the mouth

            for block in frame_blocks:
                dct_feature = whole_mouth_dct(block)
                #print(len(dct_feature))
                features.append(dct_feature)
            
            #print(np.shape(features))

            features.append(frame[1])
            clip_features.append(features)

        #print(np.shape(clip_features))
    
        clip["features"] = clip_features 

        #each clip contains n number of frames
        #each frame contains a number of blocks
        #and also the height and width of the mouth
        save_data(clip)
        num += 1

def train_model():
    print("Loading data...")

    #labels, data = handle_visual_features()
    #the_visual_machine(data, labels)

    audio_data, audio_labels = handle_mfcc_files()
    the_machine(audio_data, audio_labels)
    
def run_here():
    #process data by uncommenting this bit
    process_visual()
    #set_up_audio()

    #train model by uncommenting this bit
    #train_model()

run_here()