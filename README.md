# Audio_Visual_Processing_002

Repository for the second AVP coursework.
Contributors: Rho Bates and Esme Arthur-Aidoo

Last Updated: 8th of December, by Rho & Esme
Changes: added early integration to the github. added esme extracting graphs for poster on own branch

To Do:
- practice presentation

CURRENT SOFTWARE:
- Data recorded in .webm format
- Data split manually into separate names
- Each name video loaded as a series of frames
- Audio to be split from video and saved as a separate file
FOR VIDEO
- CV's mouth cascade classifier used to locate mouth region in each frame
- Find DCTs of each mouth region and label appropriately
- Using DCTs, analyse mouth region movements and train model
FOR AUDIO
- Perform same processing as Coursework 001
- Overlay noise to entire dataset to have one noisy and one clean dataset
- Obtain MFCCs for each aduio file
- Train model on noisy and clean data
COMBINE
- Late-stage integration

Uploaded from previous coursework:
- Audio recogniser with 95% accuracy
- Works with both noisy and clean data
- Runs with 15 epochs, with batch sizes of 32
- Has two Conv2D layers and runs with a learning rate of 0.001




