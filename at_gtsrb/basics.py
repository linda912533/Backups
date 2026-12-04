#!/usr/bin/env python


import numpy as np
import math
import time
import os
import copy
from keras import backend as K

import sys
import collections
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import cv2
import numpy as np
from keras import backend as K
from scipy.stats import truncnorm, norm

################################################################
#
#  initialise SIFT-based manipulations for two-player game
#
################################################################

imageEnlargeProportion = 2
maxNumOfPointPerKeyPoint = 0 
    
# should be local_featureDims, but make it 1 
local_featureDims = 1

MCTS_all_maximal_time = 10
MCTS_level_maximal_time = 10
MCTS_multi_samples = 1

span = 255/float(255)
numSpan = 1
controlledSearch = ("L1",20)

featureDims = 3

def applyManipulation(image,span,numSpan):

    image1 = copy.deepcopy(image)

    #print('span.key:', span.keys())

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

def getResponse(kp):

    return kp.response
    
def siftApplyManipulationDirect(model, image):

    image1 = copy.deepcopy(image)

    if np.max(image1) <= 1: 
        image1 = (image1*255).astype(np.uint8)
    else: 
        image1 = image1.astype(np.uint8)

    image2 = copy.deepcopy(image)

    ls = []    
    kp_tmp = SIFT_Filtered_twoPlayer(image1)

#    sortbyResp = sorted(kp_tmp, key=getResponse, reverse=True)
#    for i in range(len(sortbyResp)):
#        print("Sort keypoint %s : %s, %s size: %s resp: %s"%(i, sortbyResp[i].pt[0], sortbyResp[i].pt[1], sortbyResp[i].size, sortbyResp[i].response))
#        if (int(sortbyResp[i].pt[0]), int(sortbyResp[i].pt[1]), sortbyResp[i].size) not in ls:
#            ls.append((int(sortbyResp[i].pt[0]), int(sortbyResp[i].pt[1]), sortbyResp[i].size))
#
#
#    print('ls:', ls)
#
#    for x, y, size in ls:
#        print('x, y, size:', x, y, size)
#        #region = int(math.sqrt(size))
#        region = 1
#        lx, ly, rx, ry = x-region, y-region, x+region, y+region
#        print('lx ly rx ry: ',lx, ly, rx, ry)
#        for i in range(0, rx-lx):
#            for j in range(0, ry-ly):
#                image2[lx+i][ly+j] = 0 if image2[lx+i][ly+j] > 0.5 else 1
#
#    return image2

    print("%s keypoints are found."%(len(kp_tmp)))
    for i in range(len(kp_tmp)):
    	  print("keypoint %s : %s, %s size: %s resp: %s"%(i, kp_tmp[i].pt[0], kp_tmp[i].pt[1], kp_tmp[i].size, kp_tmp[i].response))
    	  #(a, b) = (int(kp_tmp[i].pt[0]), int(kp_tmp[i].pt[1]))
    	   	  
    	  if (int(kp_tmp[i].pt[0]), int(kp_tmp[i].pt[1])) not in ls:
    	      ls.append((int(kp_tmp[i].pt[0]), int(kp_tmp[i].pt[1]), 0))
    	      ls.append((int(kp_tmp[i].pt[0]), int(kp_tmp[i].pt[1]), 1))
    	      ls.append((int(kp_tmp[i].pt[0]), int(kp_tmp[i].pt[1]), 2))

    #print('ls:', ls)

    for x, y, z in ls:
        #print('x, y:', x, y)
        if image2[x][y][z] > 0.5:
            image2[x][y][z] = 0
        else:
            image2[x][y][z] = 1

    return image2





def initialiseSiftKeypointsTwoPlayer(model,image,manipulated):
    
    image1 = copy.deepcopy(image)
    if np.max(image1) <= 1: 
        image1 = (image1*255).astype(np.uint8)
    else: 
        image1 = image1.astype(np.uint8)
        
    #kp_tmp = SIFT_Filtered_twoPlayer(image1)
    #for i in range(len(kp_tmp)):
    #	  print("keypoint %s : %s, %s size: %s resp: %s"%(i, kp_tmp[i].pt[0], kp_tmp[i].pt[1], kp_tmp[i].size, kp_tmp[i].response))
    
    #if len(image1.shape) > 2: 
    #    image1 = (image1*255).transpose(1, 2, 0)
    if max(image1.shape) < 100 and K.backend() == 'theano' and len(image1.shape) == 3 : 
        image1 = image1.reshape(image1.shape[1],image1.shape[2],image1.shape[0])
        image1 = cv2.resize(image1, (0,0), fx=imageEnlargeProportion, fy=imageEnlargeProportion)
        kp = SIFT_Filtered_twoPlayer(image1)
        image1 = image1.reshape(image1.shape[2],image1.shape[0],image1.shape[1])
    elif max(image1.shape) < 100 and (K.backend() == 'tensorflow' or (K.backend() == 'theano' and len(image1.shape) == 2)):   
        image1 = cv2.resize(image1, (0,0), fx=imageEnlargeProportion, fy=imageEnlargeProportion)
        kp = SIFT_Filtered_twoPlayer(image1)
    elif K.backend() == 'theano' and len(image1.shape) == 3: 
        #kp, des = SIFT_Filtered(image1)
        image1 = image1.reshape(image1.shape[1],image1.shape[2],image1.shape[0])
        kp = SIFT_Filtered_twoPlayer(image1)
        image1 = image1.reshape(image1.shape[2],image1.shape[0],image1.shape[1])
    else: 
        #kp, des = SIFT_Filtered(image1)
        kp = SIFT_Filtered_twoPlayer(image1)
                  
    print("%s keypoints are found."%(len(kp)))

    #for i in range(len(kp)):
    #	  print('keypoint ', kp[i].pt)
    #	  print("keypoint %s : %s, %s size: %s resp: %s"%(i, kp[i].pt[0], kp[i].pt[1], kp[i].size, kp[i].response))

    actions = {}
    if len(kp) == 0 : 
        print("cannot find keypoint, please try other approach ... ")
        #sys.exit()
        return  actions
        
#    actions = {}
    actions[0] = kp
    s = 1
    kp2 = []
    if len(image1.shape) == 2: 
        image0 = np.zeros(image1.shape)
    elif K.backend() == 'tensorflow': 
        image0 = np.zeros(image1.shape[:2])
    else: 
        image0 = np.zeros(image1.shape[1:])
    numOfmanipulations = 0 
    points_all = getPoints_twoPlayer(image0, kp)
    print("The pixels are partitioned with respect to keypoints.")
    for k, points in points_all.items():     # MY_MOD 
        allRegions = []
        for i in range(len(points)):
        #     print kp[i].pt
            points[i] = (points[i][0]/imageEnlargeProportion, points[i][1]/imageEnlargeProportion)
        points = list(set(points))
        num = len(points)/local_featureDims  # numOfFeatures
        i = 0
        while i < num :
            nextSpan = {}
            nextNumSpan = {}    
            ls = [] 
            for j in range(local_featureDims): 
                x = int(points[i*local_featureDims + j][0])
                y = int(points[i*local_featureDims + j][1])
                if image0[x][y] == 0 and len(image1.shape) == 2:  
                    ls.append((x,y))
                elif image0[x][y] == 0 and K.backend() == 'tensorflow': 
                    ls.append((x,y,0))
                    ls.append((x,y,1))
                    ls.append((x,y,2))
                elif image0[x][y] == 0 and K.backend() == 'theano':  
                    ls.append((0,x,y))
                    ls.append((1,x,y))
                    ls.append((2,x,y))
                image0[x][y] = 1
            
            if len(ls) > 0: 
                for j in ls: 
                    nextSpan[j] = span
                    nextNumSpan[j] = numSpan            
                oneRegion = (nextSpan,nextNumSpan,local_featureDims)
                allRegions.append(oneRegion)
            i += 1
        actions[s] = allRegions
        kp2.append(kp[s-1])
        s += 1
        nprint("%s manipulations have been initialised for keypoint (%s,%s), whose response is %s."%(len(allRegions), int(kp[k-1].pt[0]/imageEnlargeProportion), int(kp[k-1].pt[1]/imageEnlargeProportion),kp[k-1].response))
        numOfmanipulations += len(allRegions)
    actions[0] = kp2
    print("the number of all manipulations initialised: %s\n"%(numOfmanipulations))
    return actions
        
def SIFT_Filtered_twoPlayer(image): #threshold=0.0):
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    #image = image.astype(np.uint8)
    #equ = cv2.equalizeHist(image)
    #image = np.hstack((image,equ))
    #sift = cv2.SIFT()
    #sift = cv2.SURF(400)
    sift = cv2.xfeatures2d.SIFT_create()

    kp, des = sift.detectAndCompute(image,None)
    
    return  kp
#    if len(kp) == 0 : 
#        print("cannot find keypoint, please try other approach ... ")
#        #sys.exit()
#        return  kp
#    else: 
#        return  kp
    
def getPoints_twoPlayer(image, kps): 
    import operator
    import random
    points = {}
#    if dataset != "imageNet": 
    for x in range(max(image.shape)): 
        for y in range(max(image.shape)): 
            ps = 0
            maxk = -1
            for i in range(1, len(kps)+1): 
               k = kps[i-1]
               dist2 = np.linalg.norm(np.array([x,y]) - np.array([k.pt[0],k.pt[1]]))
               ps2 = norm.pdf(dist2, loc=0.0, scale=k.size)
               if ps2 > ps: 
                   ps = ps2
                   maxk = i
            #maxk = max(ps.iteritems(), key=operator.itemgetter(1))[0]
            if maxk in points.keys(): 
               points[maxk].append((x,y))
            else: points[maxk] = [(x,y)]
    if maxNumOfPointPerKeyPoint > 0: 
        for mk in points.keys():
            beginingNum = len(points[mk])
            for i in range(beginingNum - maxNumOfPointPerKeyPoint): 
                points[mk].remove(random.choice(points[mk]))
    return points
#    else: 
#        kps = kps[:200]
#        eachNum = max(image.shape) ** 2 / len(kps)
#        maxk = 1
#        points[maxk] = []
#        for x in range(max(image.shape)): 
#            for y in range(max(image.shape)): 
#                if len(points[maxk]) <= eachNum: 
#                    points[maxk].append((x,y))
#                else: 
#                    maxk += 1
#                    points[maxk] = [(x,y)]   
#        return points             
    
'''
def GMM(image):

    import cv2
    sift = cv2.SIFT() # cv2.SURF(400) #    cv2.xfeatures2d.SIFT_create()
    #image1 = copy.deepcopy(image)
    if np.max(image) <= 1: 
        img = (image*255).astype(np.uint8)
    else: 
        img = image.astype(np.uint8)

    #if dataset == "imageNet": 
    #    imageEnlargeProportion = 1
    #else: 
    imageEnlargeProportion = 2

    #if max(image1.shape) < 100 and K.backend() == 'theano' and len(image1.shape) == 3 : 
    #    image1 = image1.reshape(image1.shape[1],image1.shape[2],image1.shape[0])
    #    image1 = cv2.resize(image1, (0,0), fx=imageEnlargeProportion, fy=imageEnlargeProportion)
    #    kp, des = sift.detectAndCompute(image1,None)
    #    image1 = image1.reshape(image1.shape[2],image1.shape[0],image1.shape[1])
    if max(img.shape) < 100 and (K.backend() == 'tensorflow' or (K.backend() == 'theano' and len(img.shape) == 2)): 
        img = cv2.resize(img, (0,0), fx=imageEnlargeProportion, fy=imageEnlargeProportion)
        kp, des = sift.detectAndCompute(image1,None)
        print('in tensorflow')
    #elif K.backend() == 'theano' and (image1.shape) == 3: 
    #    #kp, des = SIFT_Filtered(image1)
    #    image1 = image1.reshape(image1.shape[1],image1.shape[2],image1.shape[0])
    #    kp, des = sift.detectAndCompute(image1,None)
    #    image1 = image1.reshape(image1.shape[2],image1.shape[0],image1.shape[1])
    else: 
        #kp, des = SIFT_Filtered(image1)
        kp, des = sift.detectAndCompute(img,None)
        
    return  getDistribution(img, kp)
'''


    
def SIFT_Filtered(image, numOfPoints): #threshold=0.0):
    #image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    #image = image.astype(np.uint8)
    #equ = cv2.equalizeHist(image)
    #image = np.hstack((image,equ))
    #sift = cv2.SIFT() # cv2.SURF(400) #    cv2.xfeatures2d.SIFT_create()
    
    sift = cv2.xfeatures2d.SIFT_create()
    kp, des = sift.detectAndCompute(image,None)
    return  getPoints(image, kp, numOfPoints)

def getPoints(image, kp, n): 
    dist = getDistribution(image, kp)
    indices = [] #np.zeros(dist.shape)
    for i in range(len(dist)):
        for j in range(len(dist[0])): 
            indices.append(i*len(dist)+j) # [i][j] = (i,j)
    l =  np.random.choice(indices, n, p = dist.flatten())
    l2 = []
    for ind in l: 
        l2.append(getPixelLoc(ind,image))
    return dist, list(set(l2))

def getPixelLoc(ind, image):
    return (ind/len(image), ind%len(image))

######################################################################

'''
def assure_path_exists(path):
        dir = os.path.dirname(path)
        if not os.path.exists(dir):
            os.makedirs(dir)

# to check whether a specific point is 
# inconsistent for network and curve
def checkCex(model,x):
    y_predicted = model.predict(np.array([x]))
    y_p = [chooseResult(y) for y in y_predicted]
    y_actual = mapping(x)

    if (y_p[0] == 1) and (y_actual[0] == False): 
        result = True
    elif (y_p[0] == 2) and (y_actual[0] == True): 
        result = True
    else: 
        result = False
    if result == True: 
        print ("the point " + str(x) + " is a counterexample!")
    else: 
        print ("error: the point " + str(x) + " is NOT a counterexample! please check ... ")
    return result
    
def current_milli_time():
    return int(round(time.time() * 1000) % 4294967296)

'''

def diffImage(image1,image2):
    return list(zip (*np.nonzero(np.subtract(image1,image2))))    #MY_MOD
    
    
def diffPercent(image1,image2): 
        return len(diffImage(image1,image2)) / float(image1.size)
        
def numDiffs(image1,image2): 
        return len(diffImage(image1,image2))
    

    
def euclideanDistance(image1,image2):
    return math.sqrt(np.sum(np.square(np.subtract(image1,image2))))
    
def l1Distance(image1,image2):
    return np.sum(np.absolute(np.subtract(image1,image2)))

def l0Distance(image1,image2):
    return np.count_nonzero(np.absolute(np.subtract(image1,image2)))


'''
def normalisation(y):
    for k in range(len(y)): 
        if y[k] < 0: y[k] = 0 
    return [y[0]/(y[0]+y[1]),y[1]/(y[0]+y[1])]


def chooseResult(y): 
    [y0,y1] = normalisation(y)
    if y0 >= y1: return 1
    else: return 2
    
def addPlotBoxes(plt,boxes,c):
    if len(boxes) > 0: 
        for bb in boxes: 
            addPlotBox(plt,bb,c)
    
def addPlotBox(plt,bb,c): 
        x = [bb[0][0],bb[1][0],bb[1][0],bb[0][0],bb[0][0]]
        y = [bb[0][1],bb[0][1],bb[1][1],bb[1][1],bb[0][1]]
        plt.plot(x,y,c)
        
def equalActivations(activation1,activation2, pk):
    if activation1.shape == activation2.shape :
        if isinstance(activation1, np.float32) or isinstance(activation1, np.float64):
            return abs(activation1 - activation2) < pk
        else: 
            bl = True
            for i in range(len(activation1)):
                bl = bl and equalActivations(activation1[i],activation2[i], pk)
            return bl
    else: print("not the same shape of two activations.")

'''
    
def mergeTwoDicts(x,y):
    z = x.copy()
    z.update(y)
    return z
    
    
############################################################
#
#  SIFT auxiliary functions
#
################################################################

#def withKL(dist,const,image1,image2):
#
#    import scipy
#    dist1, dist2 = GMM(image1), GMM(image2)
#    return dist + const * scipy.stats.entropy(dist1.flatten(),dist2.flatten())

    
 

def getDistribution(image, kp):

    import matplotlib.pyplot as plt
    import scipy
    from scipy.stats import multivariate_normal
    import scipy.stats
    import numpy.linalg
    
    dist = np.zeros(image.shape[:2])
    i = 1
    for  k in kp: 
        #print(i)
        i += 1
        a = np.array((k.pt[0],k.pt[1]))
        for i in range(len(dist)): 
            for j in range(len(dist[0])): 
                b = np.array((i,j))
                dist2 = numpy.linalg.norm(a - b)
                dist[i][j] += scipy.stats.norm.pdf(dist2, loc=0.0, scale=k.size) * k.response
                    
    return dist / np.sum(dist)
    
############################################################
#
#  auxiliary functions
#
################################################################
    
def getWeight(wv,bv,layerIndex):
    wv = [ (a,(p,c),w) for (a,(p,c),w) in wv if p == layerIndex ]
    bv = [ (p,c,w) for (p,c,w) in bv if p == layerIndex ]
    return (wv,bv)
    
def numberOfFilters(wv):
    return np.amax(list(zip (*(list(zip (*wv))[1])  ))[1])

#  the features of the last layer
def numberOfFeatures(wv):
    return np.amax(list(zip (*(list(zip (*wv))[0])  ))[1])
    
def otherPixels(image, ps):
    ops = []
    if len(image.shape) == 2: 
          for i in range(len(image)): 
              for j in range(len(image[0])): 
                  if (i,j) not in ps: ops.append((i,j))
    return ops
 
    
#######################################################
#
#  show detailedInformation or not
#  FIXME: check to see if they are really needed/used
#
#######################################################

def nprint(str):
    return      
        
    
def saveImg(layer,image,filename):
    """
    Render a given numpy.uint8 2D array of pixel data.
    """
    import matplotlib
    matplotlib.pyplot.switch_backend('agg')
    import matplotlib.pyplot as plt

#    fig = plt.figure()
#    ax = fig.add_subplot(1,1,1)

#    imgplot = ax.imshow(image * 255, cmap=matplotlib.cm.Greys)
#    imgplot.set_interpolation('nearest')
#    ax.xaxis.set_ticks_position('top')
#    ax.yaxis.set_ticks_position('left')
#    plt.savefig(filename)
    
    plt.imsave(filename, image * 255, format="png", cmap=matplotlib.cm.Greys)    


def saveImgCifar(layer, image, filename):
    """
    """
    import cv2
    import copy

    image_cv = copy.deepcopy(image)
    #image_cv = image_cv.transpose(1, 2, 0)
    
    #print(np.amax(image),np.amin(image))
    
    if np.max(image_cv) <= 1: 
        image_cv1 = (image_cv*255).astype(np.uint8)
    else: 
        image_cv1 = image_cv.astype(np.uint8)
    

    params = list()
    params.append(cv2.IMWRITE_PNG_COMPRESSION)
    params.append(0)
    
    cv2.imwrite(filename, image_cv1, params)

    # from matplotlib import pyplot
    # import matplotlib as mpl
    # fig = pyplot.figure()
    # ax = fig.add_subplot(1,1,1)
    # # image = image.reshape(3,32,32).transpose(1,2,0)
    # imgplot = ax.imshow(image.T, cmap=mpl.cm.Greys)
    # imgplot.set_interpolation('nearest')
    # ax.xaxis.set_ticks_position('top')
    # ax.yaxis.set_ticks_position('left')
    # pyplot.savefig(filename)


############################################################
#
#  initialise a region for the input (only for searchMCTS)
#
################################################################   


repeatedManipulation = "disallowed"

 
def initialiseRegionActivation(model,manipulated,image): 

#    config = NN.getConfig(model)

    # get the type of the current layer
#    layerType = getLayerType(model,0)
    #[ lt for (l,lt) in config if l == 0 ]
    #if len(layerType) > 0: layerType = layerType[0]
    #else: print "cannot find the layerType"
    
    #print len(manipulated)

    layerType = "InputLayer"

    if layerType == "InputLayer":
        nextSpan = {}
        nextNumSpan = {}
        # print('featureDims:', featureDims, 'image.size:', image.size, 'manipulated:', manipulated)
        if len(image.shape) == 2: 
            # decide how many elements in the input will be considered
            if image.size < featureDims : 
                numDimsToMani = image.size 
            else: numDimsToMani = featureDims
            # get those elements with maximal/minimum values
            ls = getTop2DActivation(image,manipulated,[],numDimsToMani,-1)


        for i in ls: 
            nextSpan[i] = span
            nextNumSpan[i] = numSpan

    else: 
        print ("initialiseRegionActivation: Unknown layer type ... ")
    
    # print "nextSpan: %s nextNumSpan: %s numDimsToMani: %s"%(nextSpan,nextNumSpan,numDimsToMani)
    return (nextSpan,nextNumSpan,numDimsToMani)
    
    

    
############################################################
#
#  auxiliary functions (only for searchMCTS)
#
################################################################
    
# This function only suitable for the input as a list, not a multi-dimensional array

def getTopActivation(image,manipulated,layerToConsider,numDimsToMani): 

    avoid = repeatedManipulation == "disallowed"
    
    #avg = np.sum(image)/float(len(image))
    #nimage = list(map(lambda x: abs(avg - x),image))
    avg = np.average(image)
    nimage = np.absolute(image - avg) 

    topImage = {}
    toBeDeleted = []
    for i in range(len(image)):
        print('nimage ', i, ' :', nimage[i])
        if len(topImage) < numDimsToMani and ((not avoid) or (i not in manipulated)):
            print('topImage ', i) 
            topImage[i] = nimage[i]
        else: 
            bl = False
            for k, v in topImage.items():
                print('k, v:', k, v)
                #if v < nimage[i] and not (k in toBeDeleted) and ((not avoid) or (i not in manipulated)):
                if (v-nimage[i]).any() and not (k in toBeDeleted) and ((not avoid) or (i not in manipulated)):
                        toBeDeleted.append(k)
                        bl = True
                        break
            if bl == True: 
                topImage[i] = nimage[i]
    for k in toBeDeleted: 
        del topImage[k]
    return topImage.keys()

def getTop2DActivation(image,manipulated,ps,numDimsToMani,layerToConsider): 

    avoid = repeatedManipulation == "disallowed"
            
    avg = np.average(image)
    nimage = np.absolute(image - avg) 
   
    # print"getTop2DActivation: image.shape %s manipulated:%s ps:%s numDimsToMani:%s layerToConsider:%s"%(image.shape,manipulated,ps,numDimsToMani,layerToConsider)
    # print('avg:', avg, 'nimage:', nimage.shape)

    topImage = {}
    toBeDeleted = []
    for i in range(len(image)):
        for j in range(len(image[0])):
            if len(topImage) < numDimsToMani and ((not avoid) or ((i,j) not in manipulated)): 
                topImage[(i,j)] = nimage[i][j]
            else: 
                bl = False 
                for (k1,k2), v in topImage.items():
                    if v < nimage[i][j] and not ((k1,k2) in toBeDeleted) and ((not avoid) or ((i,j) not in manipulated)):  
                        toBeDeleted.append((k1,k2))
                        bl = True
                        break
                if bl == True: 
                    topImage[(i,j)] = nimage[i][j]

    for (k1,k2) in toBeDeleted: 
        del topImage[(k1,k2)]
   
    # print"topImage: %s topImage.keys(): %s"%(topImage,topImage.keys())

    return topImage.keys()
    

def initialiseRegions(model,image,manipulated):
    allRegions = []
    num = image.size/featureDims
    newManipulated1 = []
    newManipulated2 = manipulated
    while num > 0 : 
        oneRegion = initialiseRegionActivation(model,newManipulated2,image)
        allRegions.append(oneRegion)
        newManipulated1 = copy.deepcopy(newManipulated2)
        #print('newMani2:', newManipulated2, 'oneRegion[0].key:', oneRegion[0].keys())
        newManipulated2 = list(set(newManipulated2 + list(oneRegion[0].keys())))
        #print('newMani:', newManipulated2)
        if newManipulated1 == newManipulated2: break
        num -= 1
    return allRegions

#def initialiseRegion(model,image,manipulated): 
#    return initialiseRegionActivation(model,manipulated,image)
