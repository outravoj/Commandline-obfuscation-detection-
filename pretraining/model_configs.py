MODEL_CONFIGS = {
    "large" : {
        "discriminator":{
            "embedding_size": 128,
            "hidden_size": 256,
            "num_hidden_layers": 8,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "max_position_embedding": 1000
        },
        "generator":{
            "embedding_size": 128,
            "hidden_size": 64,
            "num_hidden_layers": 8,
            "intermediate_size": 256,
            "num_attention_heads": 1,
            "max_position_embedding": 1000
        }
    },
    "medium" : {
        "discriminator":{
            "embedding_size": 128,
            "hidden_size": 256,
            "num_hidden_layers": 4,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "max_position_embedding": 1000
        },
        "generator":{
            "embedding_size": 128,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 256,
            "num_attention_heads": 1,
            "max_position_embedding": 1000
        }
    },
    "small" : {
        "discriminator":{
            "embedding_size": 128,
            "hidden_size": 256,
            "num_hidden_layers": 2,
            "intermediate_size": 1024,
            "num_attention_heads": 4,
            "max_position_embedding": 1000
        },
        "generator":{
            "embedding_size": 128,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 1,
            "max_position_embedding": 1000
        }
    },
    "miniature" : {
        "discriminator":{
            "embedding_size": 32,
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "intermediate_size": 256,
            "num_attention_heads": 2,
            "max_position_embedding": 1000
        },
        "generator":{
            "embedding_size": 16,
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "intermediate_size": 64,
            "num_attention_heads": 1,
            "max_position_embedding": 1000
        }
    }
}