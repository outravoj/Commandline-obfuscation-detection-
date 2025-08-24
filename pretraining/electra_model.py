from transformers import ElectraForPreTraining, ElectraForMaskedLM, ElectraConfig
import torch
import torch.nn.functional as F


def sample(logits, discriminator_labels, ids, generator_labels):
    tokens_distribution = F.softmax(logits[discriminator_labels], dim=-1)
    tokens_sampled = torch.multinomial(tokens_distribution, 1).squeeze()

    new_ids, discriminator_labels_new = ids.clone(), discriminator_labels.clone()
    new_ids[discriminator_labels] = tokens_sampled
    discriminator_labels_new[discriminator_labels] = new_ids[discriminator_labels] != generator_labels[discriminator_labels]

    return new_ids, discriminator_labels_new.float()


def get_model_size(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    return (param_size + buffer_size) / 1024 ** 2


class ElectraModel(torch.nn.Module):
    def __init__(self, model_config, vocab_size):
        super().__init__()
        self.electra_discriminator = ElectraForPreTraining(ElectraConfig(**model_config["discriminator"], vocab_size=vocab_size))
        self.electra_generator = ElectraForMaskedLM(ElectraConfig(**model_config["generator"], vocab_size=vocab_size))
    
        self.print_model_sizes()

    def forward(self, ids, attention_masks, labels, discriminator_labels):
        generator_output = self.electra_generator(input_ids=ids, attention_mask=attention_masks, labels=labels)
        generator_loss = generator_output.loss

        #  obtain the new token ids and labels for discriminator
        with torch.no_grad():
            generator_accuracy = (discriminator_labels*(torch.argmax(generator_output.logits, dim=-1)==labels)).sum()/discriminator_labels.sum()
            new_ids, discriminator_labels_new = sample(generator_output.logits, discriminator_labels, ids, labels)  # obtain new replaced ids

        #  let the discriminator predict which tokens where predicted by the generator and compute loss only over non-padded tokens
        discriminator_output = self.electra_discriminator(input_ids=new_ids.to(torch.int), attention_mask=attention_masks, labels=discriminator_labels_new)
        discriminator_loss = discriminator_output.loss
        
        with torch.no_grad():
            predictions = torch.round((torch.sign(discriminator_output.logits.detach()) + 1) / 2)
            correct_guesses = (predictions == discriminator_labels_new).to(torch.float32)
            discriminator_unpad_accuracy = (correct_guesses * attention_masks).sum() / attention_masks.sum()  # compute accuracy on non pad tokens

        total_loss = generator_loss + 50*discriminator_loss  # 50 is constant taken from electra paper, due to classes cardinalities the discriminattor has much lower loss
        
        return [total_loss, generator_loss.detach(), discriminator_loss.detach(), generator_accuracy, discriminator_unpad_accuracy]

    def print_model_sizes(self):
        print('Discriminator model size: {:.3f}MB'.format(get_model_size(self.electra_discriminator)))
        print('Generator model size: {:.3f}MB'.format(get_model_size(self.electra_generator)))
