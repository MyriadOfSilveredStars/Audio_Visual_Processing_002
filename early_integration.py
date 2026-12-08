from actions import *
from keras import layers, Model, utils, Input
#from tensorflow.keras.layers import concatenate

 

# the current issue is that the audio mfccs are shaped: 13, 234, 1
# and the visual coefficients are shaped: 52, 40, 1147
# nawt exactly a match
# i think we can have multiple input layers tho

def looks_to_the_moon():
    #create the model
    numClasses = 20 #number of classes there are
    model = Sequential()

    #input layers
    model.add(InputLayer(input_shape=(52, 40, 32)))
    model.add(InputLayer(input_shape=(13, 234, 1)))

    #hidden decision layers
    model.add(Conv2D(64, (3, 3), activation='relu'))
    model.add(Conv2D(64, (3, 3), activation='relu'))

    #converging decisions into one output
    model.add(MaxPooling2D(pool_size=(3, 3)))
    model.add(Flatten())
    model.add(Dense(256))
    model.add(Activation('relu'))
    model.add(Dense(numClasses))
    model.add(Activation('softmax')) #for multi-class classifiers

    return model


def five_pebbles():
    inp1 = layers.Input((52, 40, 32))
    inp2 = layers.Input((13, 234, 1))

    x1 = layers.Flatten()(inp1)
    x2 = layers.Flatten()(inp2)

    x = layers.concatenate([x1, x2])
    x = layers.Dense(32)(x)

    out = layers.Dense(20, activation='sigmoid')(x)

    model = Model([inp1, inp2], out)

    utils.plot_model(model, show_layer_names=False, show_shapes=True)
    return model

def deep_thought(vis_data, aud_data, aud_labels, vis_labels):
    print("Running the machine...")

    label_encoder = LabelEncoder()
    classes = ['AARON', 'ALEX', 'ALI', 'CHARLIE', 'HARRIET', 'JACEK', 'JACK', 'JADE', 'JOSHUA', 'MASON', 'NATHAN', 'NICHOLAS', 'SAM', 'SAMUEL', 'SEAN', 'TOBY', 'TOMMY', 'XINGCHEN', 'ZIANG', 'ZIHAN']
    label_encoder = label_encoder.fit(classes)
    new_aud_labels = to_categorical(label_encoder.transform(aud_labels))
    new_vis_labels = to_categorical(label_encoder.transform(vis_labels))

    #split the data into 80% training, 10% validation, and 10% testing
    aud_X_train, aud_X_tmp, aud_y_train, aud_y_tmp = train_test_split(aud_data, new_aud_labels, test_size=0.2, random_state=0)
    #use the temp value to split the 20% into validation and test
    aud_X_val, aud_X_test, aud_y_val, aud_y_test = train_test_split(aud_X_tmp, aud_y_tmp, test_size=0.5, random_state=0)

    vis_X_train, vis_X_tmp, vis_y_train, vis_y_tmp = train_test_split(vis_data, new_vis_labels, test_size=0.2, random_state=0)
    vis_X_val, vis_X_test, vis_y_val, vis_y_test = train_test_split(vis_X_tmp, vis_y_tmp, test_size=0.5, random_state=0)

    if np.array_equal(aud_y_train,vis_y_train):
        print("They equal")

    aud_X_train = np.array(aud_X_train)
    vis_X_train = np.array(vis_X_train)
    aud_X_val = np.array(aud_X_val)
    vis_X_val = np.array(vis_X_val)
    aud_X_test = np.array(aud_X_test)
    vis_X_test = np.array(vis_X_test)

    num_epochs = 15
    num_batch_size = 32

    #now create the model
    model = five_pebbles()
    model.summary()

    print("Fitting data to model")
    model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer=Adam(learning_rate=0.001))
    history = model.fit([aud_X_train, vis_X_train], aud_y_train, validation_data=([aud_X_val, vis_X_val], aud_y_val), batch_size=num_batch_size, epochs=num_epochs, verbose=1)
    #get accuracy
    get_accuracy(model, [aud_X_test, vis_X_test], aud_y_test)


def normalise_data(full_data):
    print("Normalising data...")

    max_mfcc = 234 #the maximum sets of 40
    mfcc_filler = np.zeros((40)) #filler array
    desired_shape = (13, max_mfcc)

    max_coefficent = 52 #the max number of frames
    coefficient_filler = np.zeros((40, 32)) #filler array
    block_size = 32

    normalised_mfcc = []
    normalised_coefficients = []
    vis_labels = []
    aud_labels = []

    labels = []
    mix_data = []


    for data in full_data:
        #normalise the mfccs:

        if data["mfcc"].shape != desired_shape:
            if data["mfcc"].shape[1] > 500:
                continue #some are way too big, ignore these
            mfcc_data = np.pad(data["mfcc"],[(0, desired_shape[i] - data["mfcc"].shape[i]) for i in range(len(data["mfcc"].shape))],"constant")
            mix_data.append(mfcc_data)
            normalised_mfcc.append(mfcc_data)
            labels.append(data["label"])
            aud_labels.append(data["label"])
        else:
            mix_data.append(data["mfcc"])
            normalised_mfcc.append(data["mfcc"])
            labels.append(data["label"])
            aud_labels.append(data["label"])

        #normalise the coefficients:
        #should be shape: 52, 40, 32
        #pad each data to the max number of frames
        #print("Number of frames: ", len(data["coefficient"])) #number of frames

        new_coef = []
        for frame in data["coefficient"]:
            new_frame = []
            height_width = frame.pop()
            if len(frame) != 40:
                #print(len(frame))
                continue
            for block in frame:
                if len(block) < 32:
                    block = np.pad(block, (0, 32 - len(block)), "constant")
                #print(len(block))
                new_frame.append(block)
            #print(np.shape(new_frame))
            new_coef.append(new_frame)

        while len(new_coef) < 52:
            new_coef.append(coefficient_filler)
        #print("Length of coefficient: ", len(new_coef))
        #print("Shape of coefficient: ", np.shape(new_coef))

        
        normalised_coefficients.append(new_coef)

        labels.append(data["label"])
        vis_labels.append(data["label"])

    labels = np.array(labels)

    normalised_mfcc = np.array(normalised_mfcc)
    normalised_coefficients = np.array(normalised_coefficients)

    print("MFCC Length: ", len(normalised_mfcc))
    print("Coefficient Length: ", len(normalised_coefficients))
    
    return normalised_mfcc, normalised_coefficients, aud_labels, vis_labels
    

def handle_files():
    #get the mfccs
    os.chdir("esme_mfcc")
    all_files = os.listdir(os.getcwd())
    os.chdir("..")

    all_data = []

    for mfcc_file in all_files:
        #get the mfcc first
        os.chdir("esme_mfcc")
        file_data = unpickle_data(mfcc_file)

        mfcc_data = file_data["data"]
        mfcc_label = file_data["label"]

        #switch to visual coefficients
        os.chdir("..")
        os.chdir("esme_coefficients")

        file_coefficient = unpickle_data(mfcc_file)

        coefficient_data = file_coefficient["data"]
        coefficient_label = file_coefficient["label"]

        if coefficient_label != mfcc_label:
            print("Something went wrong here, chief...")

        #set up dictionary
        combined_data = {
            "label" : mfcc_label,
            "mfcc" : mfcc_data,
            "coefficient" : coefficient_data
        }

        all_data.append(combined_data)
        os.chdir("..")

    return all_data


def run_forrest():
    print("Wahoo")
    full_data = handle_files()

    aud_data, vis_data, aud_labels, vis_labels = normalise_data(full_data)

    deep_thought(aud_data, vis_data, aud_labels, vis_labels)
 


run_forrest()


