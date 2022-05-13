



TIME: running the experiment for 1 seeds
Result(MAE) for seed=0: 0.884 (31 test samples)
resnet18 1 node(s), actual=229.6s, pred=228.04019165039062s
resnet18 4 node(s), actual=58.88s, pred=59.209129333496094s
resnet18 8 node(s), actual=30.45s, pred=30.249691009521484s
resnet18 12 node(s), actual=20.55s, pred=20.544422149658203s
resnet18 16 node(s), actual=16.28s, pred=15.682016372680664s
resnet18 20 node(s), actual=13.22s, pred=12.761444091796875s
squeezenet1_0 2 node(s), actual=30.89s, pred=32.18608093261719s
squeezenet1_0 6 node(s), actual=11.77s, pred=11.415771484375s
squeezenet1_0 10 node(s), actual=7.15s, pred=7.061561584472656s
squeezenet1_0 14 node(s), actual=5.39s, pred=5.175056457519531s
squeezenet1_0 18 node(s), actual=4.12s, pred=4.121696472167969s
alexnet 1 node(s), actual=182.95s, pred=182.08969116210938s
alexnet 4 node(s), actual=49.46s, pred=49.398841857910156s
alexnet 8 node(s), actual=26.3s, pred=26.46276092529297s
alexnet 12 node(s), actual=18.66s, pred=18.765275955200195s
alexnet 16 node(s), actual=14.42s, pred=14.90676498413086s
alexnet 20 node(s), actual=12.33s, pred=12.588532447814941s
vgg16 2 node(s), actual=318.45s, pred=324.0238952636719s
vgg16 6 node(s), actual=112.34s, pred=112.71643829345703s
vgg16 10 node(s), actual=69.62s, pred=70.25479125976562s
vgg16 14 node(s), actual=52.78s, pred=52.03653335571289s
vgg16 18 node(s), actual=41.38s, pred=41.90997314453125s
densenet161 1 node(s), actual=588.02s, pred=580.3199462890625s
densenet161 3 node(s), actual=197.37s, pred=198.00912475585938s
densenet161 5 node(s), actual=119.94s, pred=120.74636840820312s
densenet161 7 node(s), actual=87.5s, pred=87.55205535888672s
densenet161 20 node(s), actual=32.13s, pred=33.50675582885742s
googlenet 2 node(s), actual=77.18s, pred=78.51661682128906s
googlenet 4 node(s), actual=39.6s, pred=39.84885025024414s
googlenet 6 node(s), actual=26.82s, pred=26.751089096069336s
googlenet 8 node(s), actual=20.43s, pred=20.163124084472656s



# mac m1 = 1st line
# linux gpu = 2nd line
 

resnet18 32         429.7884862422943 437.38158798217773 422.8239748477936 427.01680088043213
                    122.33943295478821 122.39326763153076

alexnet 64          1609.1496460437775
                    145.24284505844116

alexnet 224         2631.3967587947845
                    

vgg16 48                4019.111660003662
                    

squeezenet1_0 32        105.66744780540466 104.21651601791382 104.82194089889526 107.68819308280945 106.0315580368042 105.24043583869934
                    

dense161: 32            2587.070016145706
                    
                    
googlenet 32            450.95797300338745


shufflenet_v2_x1_0 32   2615.3214490413666


mobilenet_v2 32         75056.78528785706


mobilenet_v3_large 32   66778.78290915489


mobilenet_v3_small 32   2801.848088979721


resnext50_32x4d 32      error?        


wide_resnet50_2 32            


mnasnet1_0 32           


efficientnet_b0 32      


efficientnet_b1 32      


efficientnet_b2 32      


efficientnet_b3 32      


efficientnet_b4 32      


efficientnet_b5 32      


efficientnet_b6 32      


efficientnet_b7 32      


regnet_y_400mf 32       


regnet_y_800mf 32       


regnet_y_1_6gf 32       


regnet_y_3_2gf 32       


regnet_y_8gf 32         


regnet_y_16gf 32        


regnet_y_32gf 32        


regnet_y_128gf 32       


regnet_x_400mf 32       


regnet_x_800mf 32       


regnet_x_1_6gf 32       


regnet_x_3_2gf 32       


regnet_x_8gf 32         


regnet_x_16gf 32        


regnet_x_32gf 32                   


vit_b_16 32             


vit_b_32 32             


vit_l_16 32             


vit_l_32 32             


convnext_tiny 32        


convnext_small 32       


convnext_base 32        


convnext_large 32       






        allModels = "resnet18", "alexnet", "vgg16", "squeezenet1_0", "densenet161", "googlenet", "shufflenet_v2_x1_0", "mobilenet_v2", \
                    "mobilenet_v3_large", "mobilenet_v3_small", "resnext50_32x4d", "wide_resnet50_2", "mnasnet1_0", "efficientnet_b0", \
                    "efficientnet_b1", "efficientnet_b2", "efficientnet_b3", "efficientnet_b4", "efficientnet_b5", "efficientnet_b6", \
                    "efficientnet_b7", "regnet_y_400mf", "regnet_y_800mf", "regnet_y_1_6gf", "regnet_y_3_2gf", "regnet_y_8gf", \
                    "regnet_y_16gf", "regnet_y_32gf", "regnet_y_128gf", "regnet_x_400mf", "regnet_x_800mf", "regnet_x_1_6gf", \
                    "regnet_x_3_2gf", "regnet_x_8gf", "regnet_x_16gf", "regnet_x_32gf", "vit_b_16", "vit_b_32", "vit_l_16", \
                    "vit_l_32", "convnext_tiny", "convnext_small", "convnext_base", "convnext_large"
