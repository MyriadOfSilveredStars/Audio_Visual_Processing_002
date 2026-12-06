from actions import *

# the current issue is that the audio mfccs are shaped: 13, 234, 1
# and the visual coefficients are shaped: 52, 40, 1147
# nawt exactly a match
# i think we can have multiple input layers tho

def normalise_data():
    print("Normalising data...")

    max_mfcc = 234 #the maximum sets of 40
    mfcc_filler = np.zeros((40)) #filler array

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
    full_data = handle_files()


run_forrest()


