"""司法诉讼舆情重要性教学版的对外入口。

外部代码通常只需要导入 ``NewsInput``、``FinalOutput`` 和
``JudicialLitigationPipeline``；具体提示词、金额规则和 Z3 实现保持在各自模块，
避免调用者依赖内部细节。
"""

from .models import FinalOutput, NewsInput
from .pipeline import JudicialLitigationPipeline

__all__ = ["FinalOutput", "JudicialLitigationPipeline", "NewsInput"]
