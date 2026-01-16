import torch
import torch.nn.functional as F


def sample_timesteps(batch_size, device):
    return torch.rand(batch_size, device=device)


class FlowMatching:
    def __init__(self, sigma=1.0):
        self.sigma = sigma

    def training_loss(self, model, x0, t, y=None, pad_mask=None):
        noise = torch.randn_like(x0) * self.sigma
        t_view = t.view(-1, 1, 1, 1)
        x_t = (1 - t_view) * x0 + t_view * noise
        v_target = noise - x0
        v_pred = model(x_t, t, y=y, pad_mask=pad_mask)
        loss = F.mse_loss(v_pred, v_target, reduction="none")
        return loss.mean(dim=(1, 2, 3))

    @torch.no_grad()
    def sample(
        self,
        model,
        shape,
        device,
        steps,
        *,
        y=None,
        pad_mask=None,
        cfg_scale=1.0,
        y_null=None,
        pad_mask_null=None,
    ):
        x = torch.randn(shape, device=device) * self.sigma
        dt = -1.0 / steps
        for i in range(steps):
            t = torch.full((shape[0],), 1.0 - i / steps, device=device)
            if cfg_scale != 1.0 and y_null is not None:
                v_cond = model(x, t, y=y, pad_mask=pad_mask)
                v_uncond = model(x, t, y=y_null, pad_mask=pad_mask_null)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = model(x, t, y=y, pad_mask=pad_mask)
            x = x + dt * v
        return x
