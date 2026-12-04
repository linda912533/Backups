#!/usr/bin/env python

"""
sift_mcts

"""

import sys
import time
import numpy as np
import copy 
import random
import math
import ast
import stopit
import matplotlib.pyplot as plt
import matplotlib as mpl
import keras
import tensorflow
from scipy import ndimage
from keras import backend as K

from basics import *
import cifar_nn as NN
from mcts_twoPlayer import mcts_twoPlayer
#from searchMCTS import searchMCTS

'''
def applyManipulation(image,span,numSpan):

    image1 = copy.deepcopy(image)

    for elt in span.keys(): 
        if len(elt) == 2: 
            (fst,snd) = elt 
            if 1 - image[fst][snd] < image[fst][snd] : image1[fst][snd] -= numSpan[elt] * span[elt]
            else: image1[fst][snd] += numSpan[elt] * span[elt]
            if image1[fst][snd] < 0: image1[fst][snd] = 0
            elif image1[fst][snd] > 1: image1[fst][snd] = 1
        elif len(elt) == 3: 
            (fst,snd,thd) = elt 
            if 1 - image[fst][snd][thd] < image[fst][snd][thd] : image1[fst][snd][thd] -= numSpan[elt] * span[elt]
            else: image1[fst][snd][thd] += numSpan[elt] * span[elt]
            if image1[fst][snd][thd] < 0: image1[fst][snd][thd] = 0
            elif image1[fst][snd][thd] > 1: image1[fst][snd][thd] = 1
    return image1

'''    

'''
def predictImage(model, image):
	
    #print('x_batch:', x_batch.shape, 'y_batch:', y_batch.shape, 'length y_batch:', len(y_batch))
    #x_batch_re = x_batch.reshape(x_batch.shape[0], 28, 28, 1)
    #x_batch_re = x_batch_re.astype('float32')
    ##print('x_batch_re:', x_batch_re)
    ##x_batch_re /= 255
    #y_batch_re = np_utils.to_categorical(y_batch, 10)
    ##print('x_batch_re shape:', x_batch_re.shape, 'y_batch_re shape:', y_batch_re.shape, 'x_batch_re[2] max value:', x_batch_re[2].max(), 'x_batch_re[2] value:', x_batch_re[2])

    ## image(28, 28)
    img = np.expand_dims(np.expand_dims(image, axis=2), axis=0)
    #img = np.expand_dims(image, axis=0)
    img_pre = model.predict(img)
    newClass = np.argmax(np.ravel(img_pre))
    confident = np.amax(np.ravel(img_pre))
    print('img_pre', img_pre, 'new class:', newClass, 'cf:', confident)
    print('image shape', image.shape, 'img shape', img.shape)
    
    return (newClass, confident)
'''	
	
'''
def main():

    model = loadData()
    dc = dataCollection()
                    
    # handle a set of inputs starting from an index
    succNum = 0
    for whichIndex in range(startIndexOfImage,startIndexOfImage + dataProcessingBatchNum):
        print ("\n\nprocessing input of index %s in the dataset: " %(str(whichIndex)))
        succ = handleOne(model,dc,whichIndex)
        if succ == True: succNum += 1
    dc.addSuccPercent(succNum/float(dataProcessingBatchNum))
    dc.provideDetails()
    dc.summarise()
    dc.close()
'''
    
def LABELS(index):
    labels = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog',
          'horse', 'ship', 'truck']
    return labels[index]

def sift_apply_direct(model, image):
	
    re = False	  
    start_time = time.time()	  
    print ("directly apply manupulation on the image ... ")
    (originalClass,originalConfident) = NN.predictImage(model,image)
    print('originalClass: ', originalClass, 'originalConfident: ', originalConfident)

    image1 = siftApplyManipulationDirect(model, image)

    (newClass,newConfident) = NN.predictImage(model,image1)
    
    eudist = euclideanDistance(image,image1)
    l1dist = l1Distance(image,image1)
    l0dist = l0Distance(image,image1)
    percent = diffPercent(image,image1)
    print("euclidean distance %s"%(eudist))
    print("L1 distance %s"%(l1dist))
    print("L0 distance %s"%(l0dist))
    print("manipulated percentage distance %s"%(percent))
    print("class is changed into %s with confidence %s\n"%(newClass, newConfident))

    originalClassStr = LABELS(int(originalClass))
    newClassStr = LABELS(int(newClass))

    path0 = "%s/%s_org_as_%s_withConf_%s.png"%("image", originalClassStr, originalClassStr, originalConfident)
    path1 = "%s/%s_org_as_%s_withConf_%s.png"%("image", originalClassStr, newClassStr, newConfident)
    #saveImgCifar(-1, image, path0)
    #saveImgCifar(-1, image1, path1)

    return image1
    


## how many branches to expand 
#numOfPointsAfterEachFeature = 1

#mcts_mode  = "sift_twoPlayer"

def sift_mcts(model, image):
    
    re = False
    MCTS_all_maximal_time = 10
    MCTS_level_maximal_time = 10
    MCTS_multi_samples = 1
    
    span = 255/float(255)
    numSpan = 1
    #errorBounds = {}  ## only for safety check
    #errorBounds[-1] = 1.0
    
    start_time = time.time()
    
    print ("directly handling the image ... ")
    
    #dc.initialiseLayer(k)        
    (originalClass,originalConfident) = NN.predictImage(model,image)
    #origClassStr = dataBasics.LABELS(int(originalClass))
    print('originalClass: ', originalClass, 'originalConfident: ', originalConfident)
    #path0="%s/%s_original_as_%s_with_confidence_%s.png"%(directory_pic_string,startIndexOfImage,origClassStr,originalConfident)
    #dataBasics.save(-1,originalImage, path0)
    
    # initialise a search tree
    st = mcts_twoPlayer(model,model,image,image,-1,"cooperator")
    length = st.initialiseActions()
    
    if length == 0 :
         return (image, False, originalClass, originalClass, 0, 0, 0, 0, 0)

    st.setManipulationType("sift_twoPlayer")

    start_time_all = time.time()
    runningTime_all = 0
    numberOfMoves = 0
    print("best possible one is %s"%(str(st.bestCase)))
    while st.terminalNode(st.rootIndex) == False and st.terminatedByControlledSearch(st.rootIndex) == False and runningTime_all <= MCTS_all_maximal_time: 
         print("the number of moves we have made up to now: %s"%(numberOfMoves))
         eudist = st.euclideanDist(st.rootIndex)
         l1dist = st.l1Dist(st.rootIndex)
         l0dist = st.l0Dist(st.rootIndex)
         percent = st.diffPercent(st.rootIndex)
         diffs = st.diffImage(st.rootIndex)
         print("euclidean distance %s"%(eudist))
         print("L1 distance %s"%(l1dist))
         print("L0 distance %s"%(l0dist))
         print("manipulated percentage distance %s"%(percent))
         print("manipulated dimensions %s"%(diffs))

         start_time_level = time.time()
         runningTime_level = 0
         childTerminated = False
         while runningTime_level <= MCTS_level_maximal_time: 
             (leafNode,availableActions) = st.treeTraversal(st.rootIndex)
             newNodes = st.initialiseExplorationNode(leafNode,availableActions)
             for node in newNodes: 
                 (childTerminated, value) = st.sampling(node,availableActions)
                 #if childTerminated == True: break
                 st.backPropagation(node,value)
             #if childTerminated == True: break
             runningTime_level = time.time() - start_time_level   
             nprint("best possible one is %s"%(str(st.bestCase)))
         bestChild = st.bestChild(st.rootIndex)
         #st.collectUselessPixels(st.rootIndex)
         st.makeOneMove(bestChild)
                
         image1 = st.applyManipulationToGetImage(st.spans[st.rootIndex],st.numSpans[st.rootIndex])
         diffs = st.diffImage(st.rootIndex)
         #path0="%s/%s_temp_%s.png"%(directory_pic_string,startIndexOfImage,len(diffs))
         #dataBasics.save(-1,image1,path0)
         (newClass,newConfident) = NN.predictImage(model,image1)
         nprint("new class %s confidence: %s"%(newClass, newConfident))
         if newClass != originalClass: break
                
         if childTerminated == True: break
                
         # store the current best
         (_,bestSpans,bestNumSpans) = st.bestCase
         image1 = st.applyManipulationToGetImage(bestSpans,bestNumSpans)
         #path0="%s/%s_currentBest.png"%(directory_pic_string,startIndexOfImage)
         #dataBasics.save(-1,image1,path0)
              
         numberOfMoves += 1
         runningTime_all = time.time() - start_time_all  
        
    (_,bestSpans,bestNumSpans) = st.bestCase
    #image1 = applyManipulation(st.image,st.spans[st.rootIndex],st.numSpans[st.rootIndex])
    image1 = st.applyManipulationToGetImage(bestSpans,bestNumSpans)
    (newClass,newConfident) = NN.predictImage(model,image1)
    print("best new class %s confidence: %s"%(newClass, newConfident))
    #newClassStr = dataBasics.LABELS(int(newClass))
    re = newClass != originalClass
                
    if re == True:     
         #path0="%s/%s_%s_%s_modified_into_%s_with_confidence_%s.png"%(directory_pic_string,startIndexOfImage,"sift_twoPlayer", origClassStr,newClassStr,newConfident)
         #dataBasics.save(-1,image1,path0)
         #path0="%s/%s_diff.png"%(directory_pic_string,startIndexOfImage)
         #dataBasics.save(-1,np.subtract(image,image1),path0)
         print("\nfound an adversary image within prespecified bounded computational resource. The following is its information: ")
         print("difference between images: %s"%(diffImage(image,image1)))
        
         print("number of adversarial examples found: %s"%(st.numAdv))
    
         eudist = euclideanDistance(st.image,image1)
         l1dist = l1Distance(st.image,image1)
         l0dist = l0Distance(st.image,image1)
         percent = diffPercent(st.image,image1)
         print("euclidean distance %s"%(eudist))
         print("L1 distance %s"%(l1dist))
         print("L0 distance %s"%(l0dist))
         print("manipulated percentage distance %s"%(percent))
         print("class is changed into %s with confidence %s\n"%(newClass, newConfident))
         #dc.addRunningTime(time.time() - start_time_all)
         #dc.addConfidence(newConfident)
         #dc.addManipulationPercentage(percent)
         #dc.addEuclideanDistance(eudist)
         #dc.addl1Distance(l1dist)
         #dc.addl0Distance(l0dist)

         originalClassStr = LABELS(int(originalClass))
         newClassStr = LABELS(int(newClass))

         path0 = "%s/%s_org_as_%s_withConf_%s_EU%s_L1%s_L0%s_per%s.png"%("image", originalClassStr, originalClassStr, originalConfident, eudist, l1dist, l0dist, percent)
         path1 = "%s/%s_org_as_%s_withConf_%s_EU%s_L1%s_L0%s_per%s.png"%("image", originalClassStr, newClassStr, newConfident, eudist, l1dist, l0dist, percent)
         #saveImgCifar(-1, image, path0)
         #saveImgCifar(-1, image1, path1)

         #path0="%s/%s_original_as_%s_heatmap.png"%(directory_pic_string,startIndexOfImage,origClassStr)
         #plt.imshow(GMM(image),interpolation='none')
         #plt.savefig(path0)
         #path1="%s/%s_%s_%s_modified_into_%s_heatmap.png"%(directory_pic_string,startIndexOfImage,"sift_twoPlayer", origClassStr,newClassStr)
         #plt.imshow(GMM(image1),interpolation='none')
         #plt.savefig(path1)
         del st
         return (image1, True, originalClass, newClass, newConfident, eudist, l1dist, l0dist, percent)
    else: 
         print("\nfailed to find an adversary image within prespecified bounded computational resource. ")
         del st
         return (sift_apply_direct(model, image), False, originalClass, originalClass, 0, 0, 0, 0, 0)
                
    #runningTime = time.time() - start_time   

    

def reportInfo(image,wk):

    # exit only when we find an adversarial example
    if wk == []:    
        print ("(5) no adversarial example is found in this round.")
        return (False,0,0,0,0)
    else: 
        print ("(5) an adversarial example has been found.")
        image0 = wk[0]
        eudist = euclideanDistance(image,image0)
        l1dist = l1Distance(image,image0)
        l0dist = l0Distance(image,image0)
        percent = diffPercent(image,image0)
        return (True,percent,eudist,l1dist,l0dist)
    
