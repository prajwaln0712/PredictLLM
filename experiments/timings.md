Result(MSE) for seed=0: 1204.888 (33 test samples)
resnet18 1 node(s), actual=229.6s, pred=99.79983520507812s
resnet18 2 node(s), actual=116.32s, pred=94.63775634765625s
resnet18 4 node(s), actual=58.88s, pred=84.31359100341797s
resnet18 6 node(s), actual=40.36s, pred=73.98942565917969s
resnet18 8 node(s), actual=30.45s, pred=63.665260314941406s
resnet18 10 node(s), actual=24.52s, pred=53.341094970703125s
resnet18 12 node(s), actual=20.55s, pred=43.016929626464844s
resnet18 14 node(s), actual=17.42s, pred=32.69276428222656s
resnet18 16 node(s), actual=16.28s, pred=22.36859893798828s
resnet18 18 node(s), actual=13.99s, pred=12.04443359375s
resnet18 20 node(s), actual=13.22s, pred=1.7202682495117188s
squeezenet1_0 1 node(s), actual=60.3s, pred=61.40983200073242s
squeezenet1_0 2 node(s), actual=30.89s, pred=56.24774932861328s
squeezenet1_0 4 node(s), actual=16.27s, pred=45.923583984375s
squeezenet1_0 6 node(s), actual=11.77s, pred=35.59941864013672s
squeezenet1_0 8 node(s), actual=8.82s, pred=25.275253295898438s
squeezenet1_0 10 node(s), actual=7.15s, pred=14.951087951660156s
squeezenet1_0 12 node(s), actual=6.17s, pred=4.626922607421875s
squeezenet1_0 14 node(s), actual=5.39s, pred=-5.697242736816406s
squeezenet1_0 16 node(s), actual=4.75s, pred=-16.021408081054688s
squeezenet1_0 18 node(s), actual=4.12s, pred=-26.34557342529297s
squeezenet1_0 20 node(s), actual=3.67s, pred=-36.66973114013672s
alexnet 1 node(s), actual=182.95s, pred=91.00529479980469s
alexnet 2 node(s), actual=94.59s, pred=85.84321594238281s
alexnet 4 node(s), actual=49.46s, pred=75.51904296875s
alexnet 6 node(s), actual=33.99s, pred=65.19488525390625s
alexnet 8 node(s), actual=26.3s, pred=54.8707160949707s
alexnet 10 node(s), actual=21.86s, pred=44.54655075073242s
alexnet 12 node(s), actual=18.66s, pred=34.222381591796875s
alexnet 14 node(s), actual=16.91s, pred=23.898216247558594s
alexnet 16 node(s), actual=14.42s, pred=13.574050903320312s
alexnet 18 node(s), actual=13.38s, pred=3.2498855590820312s
alexnet 20 node(s), actual=12.33s, pred=-7.07427978515625s


Result(MSE) for seed=0: 1778.612 (11 test samples)
resnet18 1 node(s), actual=229.6s, pred=121.4003677368164s
resnet18 2 node(s), actual=116.32s, pred=113.86222839355469s
resnet18 4 node(s), actual=58.88s, pred=98.78594970703125s
resnet18 6 node(s), actual=40.36s, pred=83.70966339111328s
resnet18 8 node(s), actual=30.45s, pred=68.63338470458984s
resnet18 10 node(s), actual=24.52s, pred=53.557106018066406s
resnet18 12 node(s), actual=20.55s, pred=38.48081970214844s
resnet18 14 node(s), actual=17.42s, pred=23.404541015625s
resnet18 16 node(s), actual=16.28s, pred=8.328262329101562s
resnet18 18 node(s), actual=13.99s, pred=-6.748016357421875s
resnet18 20 node(s), actual=13.22s, pred=-21.824295043945312s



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
