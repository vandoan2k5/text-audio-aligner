#MPLBACKEND=agg timeout 120 .venv/bin/python train.py 2>&1 | head -40
from torch import optim
from utils.display import *
from utils.dataset import get_audio_token_datasets
from torch.utils.data import DataLoader
from utils.paths import Paths
from models.edenTTS import EdenTTS
import time
from utils.display import stats_str, save_stats
from utils.checkpoints import save_checkpoint, restore_checkpoint
from utils.log_util import get_logger
from models.loss import *
from hparams import hparams as hp

log = get_logger(__name__)


def np_now(x: torch.Tensor): return x.detach().cpu().numpy()


torch.autograd.set_detect_anomaly(True)


def main():
    paths = Paths(hp.data_path, hp.tts_model_id, speaker=hp.speaker)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"train: {hp.tts_model_id}, checkpoint path:{paths.tts_checkpoints}, "
             f"batch_size:{hp.batch_size}, Using device:{device}")

    batch_size = hp.batch_size
    training_steps = hp.tts_max_steps
    lr = hp.lr

    log.info('\nInitialising Model...\n')
    model = EdenTTS(hp).to(device)

    optimizer = optim.Adam(model.parameters())
    restore_checkpoint('tts', paths, model, optimizer, create_if_missing=True)

    train_set, val_set, test_set = get_audio_token_datasets(
        hp.data_path, batch_size, streaming=True
    )

    audio_train(paths, model, optimizer, train_set, lr, training_steps)
    log.info('\n\n training completed!')


def audio_train(paths: Paths, model: EdenTTS, optimizer, train_set: DataLoader, lr, train_steps):
    device = next(model.parameters()).device
    for g in optimizer.param_groups:
        g['lr'] = lr

    total_iters = len(train_set)
    epochs = train_steps // total_iters + 1
    attn_weight = hp.guided_attention_loss_weight

    for e in range(1, epochs + 1):
        start = time.time()
        running_loss = 0
        ave_token_loss = 0
        ave_dur_loss = 0
        ave_guided_attn_loss = 0

        for i, batch in enumerate(train_set, 1):
            text_ids, text_lens, audio_ids, audio_lens = [v.to(device) for v in batch]

            # Forward
            outputs = model(text_ids, text_lens, audio_ids, audio_lens)
            step = model.get_step()
            log_dur_pred, log_dur_target, token_logits, alpha, reconst_alpha = outputs

            # Compute losses
            # 1. Token prediction loss (cross-entropy)
            t_loss = token_loss_func(token_logits, audio_ids, audio_lens, ignore_index=0)

            # 2. Duration loss
            d_loss = duration_loss_func(log_dur_pred, log_dur_target, text_lens)

            # 3. Guided attention loss
            g_loss = guided_atten_loss_func(alpha, text_lens, audio_lens)

            # Total loss
            loss = t_loss + d_loss + attn_weight * g_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Stats
            ave_token_loss += t_loss.item()
            ave_dur_loss += d_loss.item()
            ave_guided_attn_loss += g_loss.item()
            running_loss += loss.item()

            stats = {
                "ave_token": ave_token_loss / i,
                "token": t_loss.item(),
                "ave_dur": ave_dur_loss / i,
                "dur": d_loss.item(),
                "ave_guided_attn": ave_guided_attn_loss / i,
                "guided_attn": g_loss.item(),
                "aveloss": running_loss / i,
                "step": step,
                "loss": loss.item(),
            }

            speed = i / (time.time() - start)
            save_stats(stats, paths, step)

            if step % hp.tts_checkpoint_every == 0:
                ckpt_name = f'step_{step}'
                save_checkpoint('tts', paths, model, optimizer,
                                name=ckpt_name, is_silent=True)

            msg = f'| Epoch: {e}/{epochs} ({i}/{total_iters})|{stats_str(stats)} {speed:#.2} steps/s'
            if step % hp.tts_show_info_every == 0:
                log.info(msg)

            if step >= train_steps:
                save_checkpoint('tts', paths, model, optimizer, is_silent=False)
                break

        save_checkpoint('tts', paths, model, optimizer, is_silent=True)
        model.log(paths.tts_log, msg)
        with open(paths.tts_checkpoints / "epoch_loss.txt", 'a', encoding='utf-8') as fhand:
            line = f'epoch:{e}\tepoch_loss:{running_loss}\tstep:{step}\n'
            fhand.write(line)


if __name__ == "__main__":
    main()
