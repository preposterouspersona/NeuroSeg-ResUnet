from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, UpSampling2D,Concatenate, Input
from tensorflow.keras.models import Model


def batchnorm_relu(inputs):
    x=BatchNormalization()(inputs)
    x=Activation('relu')(x)
    return x

def preconv_residual_block(inputs,filters,strides=1):
     x=batchnorm_relu(inputs)
     x=Conv2D(filters,(3,3),padding="same",strides=strides)(x)
     x=batchnorm_relu(x)
     x=Conv2D(filters,(3,3),padding="same",strides=1)(x)

     s=Conv2D(filters,(1,1),padding="same",strides=strides)(inputs)
     x=x+s
     return x

def decoder(inputs,skip_features, num_filters):
    x=UpSampling2D(size=(2,2))(inputs)
    x=Concatenate()([x,skip_features])
    x=preconv_residual_block(x,num_filters,1)
    return x


def build_model(input_shape):
    inputs= Input(shape=input_shape)

    #Encoder1
    x=Conv2D(64, (3,3), padding="same", strides=1)(inputs)
    x=batchnorm_relu(x)
    x = Conv2D(64, (3, 3), padding="same", strides=1)(x)
    s= Conv2D(64,(1,1), padding="same", strides=1)(inputs) # skip connection of resnet.
    s1=x+s

    #Encoder2, Encoder3
    s2=preconv_residual_block(s1,128,2)
    s3=preconv_residual_block(s2,256,2)

    #Bottleneck
    b=preconv_residual_block(s3,512,2)

    #Decoders
    x=decoder(b,s3,256)
    x=decoder(x,s2,128)
    x=decoder(x,s1,64)

    #Classifier
    outputs=Conv2D(1, (1,1), padding="same", activation="sigmoid")(x)

    #Model
    model=Model(inputs=inputs, outputs=outputs)
    return model

if __name__=="__main__":
    input_shape=(256,256,3)
    model=build_model(input_shape)
    model.summary()
